"""既存DB(読み取り専用)の監査(仕様2)。docs/review_data_audit.md を生成する。"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from raceverse.adapters.race_data import RACE_KEY, make_race_id
from raceverse.config import DEFAULT_DB, ROOT
from raceverse.review.adapters import ReviewData
from raceverse.review.lap_reference import build_section_table, course_key

DOCS = ROOT / "docs" / "review_data_audit.md"

COLUMN_MAP = [
    ("レース識別", "NL_RA_RACE / NL_SE_RACE_UMA", "idYear, idMonthDay, idJyoCD, idKaiji, idNichiji, idRaceNum (6列複合キー) → race_id='年-月日-場-回-日-R'"),
    ("日付・競馬場・開催", "NL_RA_RACE", "idYear+idMonthDay=開催年月日, idJyoCD=競馬場, idKaiji=開催回次, idNichiji=開催日次, RaceInfoYoubiCD=曜日"),
    ("コース・距離", "NL_RA_RACE", "Kyori, TrackCD(芝10-22/ダ23-29/障51-59, 内外回りを含む), CourseKubunCD(芝A-D, ダは空)"),
    ("クラス", "NL_RA_RACE", "GradeCD(A=G1,B=G2,C=G3,L=Listed,D,E), JyokenInfoJyokenCD0-4(701=新馬,703=未勝利,005=1勝,010=2勝,016=3勝,999=OP), JyokenInfoSyubetuCD(11=2歳,12=3歳,13=3歳以上,14=4歳以上); JyokenName は2024年以降空"),
    ("頭数", "NL_RA_RACE", "SyussoTosu, TorokuTosu, NyusenTosu"),
    ("発走時刻", "NL_RA_RACE", "HassoTime (HHMM)"),
    ("全馬の走破時計", "NL_SE_RACE_UMA", "Time (MSST: 分1桁+秒2桁+0.1秒), 上がり3F=HaronTimeL3, L4=HaronTimeL4"),
    ("ラップ", "NL_RA_RACE", "LapTime0..24 (0.1秒, 200m刻み。端数距離は先頭区間が端数), HaronTimeS3/L3(前後3F)。先頭馬の区間タイム"),
    ("馬場", "NL_RA_RACE", "TenkoBabaSibaBabaCD / TenkoBabaDirtBabaCD(1良-4不良), TenkoBabaTenkoCD(天候)。日別の馬場差は未保存→時計から推定"),
    ("コーナー通過", "NL_SE_RACE_UMA / NL_RA_RACE", "Jyuni1c-4c(順位), CornerInfo0-3Corner/Syukaisu/Jyuni(馬群間隔記号つき原文。例 '(*3,5)(1,7)4(8,10)-12')"),
    ("不利DB", "なし", "リポジトリ・race.db内に存在しない(下記)。NL_SE_RACE_UMA.IJyoCD(異常区分: 取消/除外/中止等)のみ"),
    ("その他", "NL_SE_RACE_UMA", "Wakuban, Umaban, KettoNum(馬ID), KisyuCode, Futan(0.1kg), ChakusaCD(着差), KakuteiJyuni, BaTaijyu, Odds, Ninki(検証用のみ)"),
]


def _md(frame: pd.DataFrame) -> str:
    frame = frame.reset_index()
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    divider = "|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, divider] + body)


def _read(connection: sqlite3.Connection, sql: str) -> pd.DataFrame:
    return pd.read_sql_query(sql, connection)


def run_audit(data: ReviewData, db_path: Path = DEFAULT_DB) -> Dict:
    races, runs = data.races, data.runs
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = _read(connection, "SELECT name FROM sqlite_master WHERE type='table'")["name"].tolist()
        counts = {t: int(connection.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]) for t in tables}
        ra = _read(connection, "SELECT headDataKubun, COUNT(*) n FROM NL_RA_RACE GROUP BY 1")
        keys = ", ".join(RACE_KEY)
        dup_ra = int(connection.execute(
            f"SELECT COUNT(*) FROM (SELECT 1 FROM NL_RA_RACE WHERE headDataKubun='7' GROUP BY {keys} HAVING COUNT(*)>1)").fetchone()[0])
        dup_se = int(connection.execute(
            f"SELECT COUNT(*) FROM (SELECT 1 FROM NL_SE_RACE_UMA WHERE headDataKubun='7' GROUP BY {keys}, KettoNum HAVING COUNT(*)>1)").fetchone()[0])
        incident_like = [t for t in tables if any(w in t.upper() for w in ("INCIDENT", "FURI", "TROUBLE"))]
    finally:
        connection.close()
    runs_ok = runs[runs["finish"] > 0]
    by_year = pd.DataFrame({
        "year": races["date"].dt.year,
        "laps_ok": races["race_id"].isin(set(build_section_table(races, data.laps)["race_id"])),
        "win_time": races["win_time_sec"].notna(), "class": races["class_label"].notna(),
        "hasso": races["hasso_minute"].notna(), "corner_str": races["race_id"].isin(set(data.corner_strings["race_id"])),
    }).groupby("year").mean().round(4)
    run_year = pd.DataFrame({
        "year": runs["date"].dt.year, "time": runs["time_sec"].notna(), "last3f": runs["last3f_sec"].notna(),
        "c1": runs["c1"] > 0, "c2": runs["c2"] > 0, "c3": runs["c3"] > 0, "c4": runs["c4"] > 0,
    }).groupby("year").mean().round(4)
    sections = build_section_table(races, data.laps)
    lap_gap = sections.groupby("race_id")["lap_s"].sum().reindex(races["race_id"]).to_numpy() - races["win_time_sec"].to_numpy()
    se_race_ids = set(runs["race_id"])
    prize_by_class = races.assign(prize_m=races["prize_yen"] / 1e6).groupby("class_label")["prize_m"].median().round(1)
    course_counts = races.assign(ck=course_key(races)).groupby("ck").size()
    return {
        "tables": counts, "ra_head": ra, "dup_ra": dup_ra, "dup_se": dup_se, "incident_tables": incident_like,
        "by_year": by_year, "run_year": run_year,
        "join_rate": float(races["race_id"].isin(se_race_ids).mean()),
        "n_races": len(races), "n_runs": len(runs), "n_runs_finished": len(runs_ok),
        "lap_gap": {"median_abs": float(np.nanmedian(np.abs(lap_gap))), "p99_abs": float(np.nanpercentile(np.abs(lap_gap), 99)),
                    "share_over_1s": float(np.nanmean(np.abs(lap_gap) > 1.0))},
        "prize_by_class": prize_by_class, "class_counts": races["class_label"].value_counts(dropna=False),
        "course_keys": len(course_counts), "course_keys_lt30": int((course_counts < 30).sum()),
        "hasso_missing": int(races["hasso_minute"].isna().sum()),
        "date_range": (str(races["date"].min().date()), str(races["date"].max().date())),
        "warnings": data.warnings,
    }


def render_audit(result: Dict) -> str:
    lines: List[str] = [
        "# 回顧基盤 データ監査(Phase 0)", "",
        f"- 対象: `data/raw/race.db`(読み取り専用 `mode=ro`)。確定データ(headDataKubun=7)・障害除く中央10場・{result['date_range'][0]}〜{result['date_range'][1]}",
        f"- レース {result['n_races']:,} / 出走 {result['n_runs']:,}(うち着順あり {result['n_runs_finished']:,})",
        "- 生成: `python -m raceverse.review audit`(本ファイルは自動生成。手で編集しない)", "",
        "## 1. カラム対応表", "", "| 情報 | テーブル | 実カラム・型・意味 |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in COLUMN_MAP]
    lines += ["", "## 2. 結合キー・重複・結合成功率", "",
              f"- RA→SE 結合成功率(出走表のあるレース割合): **{result['join_rate']:.4f}**",
              f"- NL_RA_RACE 確定行のキー重複グループ: {result['dup_ra']}件 / NL_SE_RACE_UMA(キー+KettoNum): {result['dup_se']}件"
              "(重複は headMakeDate が新しい行を採用)",
              f"- NL_RA_RACE の headDataKubun 件数: " + ", ".join(f"{r.headDataKubun}={r.n:,}" for r in result["ra_head"].itertuples()),
              f"- 発走時刻欠損レース: {result['hasso_missing']}件", "",
              "## 3. 欠損率(レース単位の充足率。1.0=全件あり)", "", _md(result["by_year"]), "",
              "(laps_ok=ラップ25区間のうち距離に相当する区間が5〜25秒で、余剰区間が0。corner_str=CornerInfo*Jyuni に原文あり)", "",
              "### 出走単位", "", _md(result["run_year"]), "",
              "(c1-c4はそのコーナーの順位あり。短距離は1・2角が存在しないため低くなる)", "",
              "## 4. 整合性", "",
              f"- 先頭馬ラップ合計 − 勝ち時計: 絶対値の中央値 {result['lap_gap']['median_abs']:.2f}秒 / 99%点 {result['lap_gap']['p99_abs']:.2f}秒 / "
              f"1秒超 {result['lap_gap']['share_over_1s']:.4f}(ラップ合計は勝ち時計と一致するレース全体の先頭ラップ。全馬の個別ラップではない)",
              "- クラスコード検証(クラス別の本賞金中央値・百万円):", "", _md(result["prize_by_class"].to_frame()), "",
              f"- 完全同条件(場・芝ダ・距離・内外回り)のキー数 {result['course_keys']}、うち30レース未満 {result['course_keys_lt30']}(基準時計は階層縮小で扱う)", "",
              "## 5. 不利DB", "",
              f"- race.db に不利関連テーブル: {result['incident_tables'] or 'なし'}。リポジトリ内にも不利データのソースは無い。",
              "- よって `incident_count` は **NULL(未取得)** で出力し、0にしない。`review_incidents` はスキーマと正規化関数のみ用意し、外部ソース接続後に埋める。",
              "- `IJyoCD`(異常区分)は取消/除外/中止の区別でしかなく、不利(出遅れ・詰まり等)の情報ではない。", "",
              "## 6. 取得できない項目と代替", "",
              "| 項目 | 状況 | 代替 |", "|---|---|---|",
              "| 日別・時刻別の馬場差 | DBに無い | 同日・同場・同芝ダの他レースの勝ち時計残差から推定(回顧用は対象レース除外、予測用は発走前の情報のみ) |",
              "| 全馬の個別区間ラップ | 無い(先頭馬のみ) | 推定しない。通過順位とあわせ区間制約としてのみ保持 |",
              "| 馬群間隔記号の馬身換算 | 記号の定義がリポジトリ内で未確認 | 順序尺度(0横並び/1隣接/2'-'/3'=')だけ保持。`corner_gap_min/max_lengths` は常にNULL |",
              "| 当日のレース時刻内の馬場変化 | 無い(時刻ごとの馬場差は未保存) | 日単位の馬場差 + 同日内の馬場状態コード差による加算分 `track_variant_time_s`(`intraday_variant.py`)。時刻の傾きは検証で不採用 |",
              "| 斤量補正の係数 | 無い | 同一馬の連続2走の一階差分で月次walk-forward推定(`weight_adjustment.py`)。固定秒数は使わない。元の指数は変更せず別列 `absolute_speed_figure_w55` |",
              "| 不利・進路妨害 | 上記のとおり | NULL |", "",
              "## 7. データリーク懸念一覧", "",
              "| # | 懸念 | 対処 |", "|---|---|---|",
              "| 1 | 基準時計・基準ラップ・位置予測を全期間で学習すると過去の特徴に未来が混ざる | 対象月の月初より前のデータだけで月次walk-forward(`stats.past_only_moments`, `speed_figure.walk_forward_reference`) |",
              "| 2 | 馬場差の推定に対象レース自身の時計を使うと循環参照 | 回顧用は対象レースを除く leave-one-race-out。比較ペースでは2レースとも除外 |",
              "| 3 | 回顧用馬場差には同日の後続レース結果が入る | 予測用 `variant_pre`(発走前に確定した同日先行レース+直近開催日)を別系列で保持。`absolute_speed_figure_pre` も別列 |",
              "| 4 | 予想時に同じレースの回顧特徴を結合 | 馬のプロファイルは `date <` 対象日の履歴のみ(`profile_model.pre_race_profiles`)。同日の複数走も使わない |",
              "| 5 | オッズ・人気 | 回顧・プロファイルの入力に使わない(検証用のみ) |",
              "| 6 | HaronTimeL3 / HaronTimeS3 / CornerInfo は確定後データ | 回顧(事後)用途のみ。予想特徴は過去走の確定値を `date <` で参照 |",
              "| 7 | 斤量係数・日内馬場係数を全期間で推定すると過去の指数に未来が混ざる | 対象月の月初より前のペア/日だけで月次推定(`weight_adjustment.monthly_weight_coefficients`, `intraday_variant.monthly_going_coefficients`)。標本不足・符号不正・t値不足の月は未推定(NaN) |",
              "| 8 | 適性の推定に今走・同日の走が混ざる | 適性は `date <` 対象日の走だけ(`aptitude.pre_race_aptitudes`)。標準化と母集団の傾きも対象月より前だけ(`past_only_moments`, `past_only_slope`)。ハイパーパラメータは2019-2021で選び2022年以降で再確認 |", ""]
    return "\n".join(lines)


def write_audit(data: ReviewData, path: Path = DOCS, db_path: Path = DEFAULT_DB) -> Path:
    path.write_text(render_audit(run_audit(data, db_path)), encoding="utf-8")
    return path
