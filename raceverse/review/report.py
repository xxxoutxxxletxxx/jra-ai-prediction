"""数値根拠付きのレース回顧・馬の回顧(仕様4.3-G / 11-7)。保存済みの回顧DB(review_base.db)から生成する。

LLM等による主観的な回顧は使わない。文中の数値はすべてDBの値で、符号は「正 = 速い/強い」。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from raceverse.review import FEATURE_VERSION
from raceverse.review.store import DEFAULT_REVIEW_DB

TRACK_NAMES = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
               "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
CLASS_JA = {"newcomer": "新馬", "maiden": "未勝利", "class1": "1勝クラス", "class2": "2勝クラス", "class3": "3勝クラス",
            "open": "オープン", "listed": "リステッド", "g3": "G3", "g2": "G2", "g1": "G1"}
SCOPE_JA = {"same_day": "同日", "same_weekend": "同一週末", "same_meeting": "同一開催", "approx_distance": "近似距離"}


def fmt_time(seconds: Optional[float]) -> str:
    if seconds is None or not np.isfinite(seconds):
        return "-"
    minutes, rest = divmod(float(seconds), 60.0)
    return f"{int(minutes)}:{rest:04.1f}"


def _signed(value: Optional[float], digits: int = 2) -> str:
    return "-" if value is None or not np.isfinite(value) else f"{value:+.{digits}f}"


def _query(connection: sqlite3.Connection, sql: str, params: tuple) -> pd.DataFrame:
    return pd.read_sql_query(sql, connection, params=params)


def level_text(row: pd.Series) -> str:
    z, rel = row.get("race_level_vs_class"), row.get("race_time_reliability")
    if z is None or not np.isfinite(z):
        return "判定不可(基準時計なし)"
    label = "高い可能性" if z >= 1.0 else "やや高い" if z >= 0.5 else "標準的" if z > -0.5 else "低い"
    caveat = "馬場・展開補正に不確実性あり" if (rel is None or not np.isfinite(rel) or rel < 0.6) else "補正の不確実性は小さめ"
    return f"{label}({caveat})"


def race_review(race_id: str, db_path: Path = DEFAULT_REVIEW_DB, feature_version: str = FEATURE_VERSION) -> Dict:
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        race = _query(connection, "SELECT * FROM review_race_features WHERE race_id=? AND feature_version=?", (race_id, feature_version))
        if race.empty:
            raise KeyError(f"race_id not found in review DB: {race_id}")
        horses = _query(connection, "SELECT * FROM review_horse_race_features WHERE race_id=? AND feature_version=? ORDER BY finish, umaban",
                        (race_id, feature_version))
        comparisons = _query(connection, "SELECT * FROM review_race_time_comparisons WHERE target_race_id=? AND feature_version=? "
                             "ORDER BY adjusted_gap_s DESC", (race_id, feature_version))
    finally:
        connection.close()
    return {"race": race.iloc[0].to_dict(), "horses": horses, "comparisons": comparisons}


def render_race_report(race_id: str, db_path: Path = DEFAULT_REVIEW_DB, feature_version: str = FEATURE_VERSION) -> str:
    data = race_review(race_id, db_path, feature_version)
    race, horses, comparisons = data["race"], data["horses"], data["comparisons"]
    race_s = pd.Series(race)
    track = TRACK_NAMES.get(str(race["track"]), str(race["track"]))
    surface = "芝" if race["surface"] == "turf" else "ダート"
    lines = [f"# レース回顧 {race_id}", "",
             f"対象: {track}競馬場 {surface}{int(race['distance_m'])}m {CLASS_JA.get(race['class_label'], race['class_label'])} "
             f"({race['race_date']}, {int(race['field_size'])}頭, 馬場コード{int(race['going'])})",
             f"勝ち時計: {fmt_time(race['winner_time_s'])}"]
    approx = comparisons[comparisons["condition_match_level"] == "A3"]
    comparisons = comparisons[comparisons["condition_match_level"] != "A3"]
    n_cmp = len(comparisons)
    if n_cmp:
        by_scope = comparisons["comparison_scope"].value_counts()
        scope_text = " / ".join(f"{SCOPE_JA[k]}{v}件" for k, v in by_scope.items())
        best = comparisons.sort_values("raw_gap_s", ascending=False).iloc[0]
        adjusted = comparisons["adjusted_gap_s"].dropna()
        lines += [f"同日/同週末/同開催の同条件・上位クラス比較: {n_cmp}件 ({scope_text})",
                  f"上位クラス最速との実測差(最大): {_signed(best['raw_gap_s'])}秒 (比較先 {best['comparison_race_id']} "
                  f"{CLASS_JA.get(best['comparison_class'], best['comparison_class'])})",
                  f"馬場補正後の差(最大/中央値): {_signed(adjusted.max() if len(adjusted) else np.nan)} / "
                  f"{_signed(adjusted.median() if len(adjusted) else np.nan)}秒",
                  f"上位クラスの勝ち時計を上回った件数: 実測{int(comparisons['beat_higher_class_time'].sum())}/{n_cmp}, "
                  f"補正後{int(comparisons['beat_higher_class_time_adjusted'].fillna(0).sum())}/{int(adjusted.shape[0])}"]
    else:
        lines.append("同日/同週末/同開催の同条件・上位クラス比較: 0件(比較対象なし → NULL。異距離の時計は秒のまま比較せず、近似距離(A3)として別に扱う)")
    if len(approx):
        gaps = approx["adjusted_gap_s"].dropna()
        lines.append(f"近似距離(比較{int(approx['comparison_race_id'].nunique())}レース, 基準時計の比で換算。実測差は定義できない)の補正後差(最大/中央値): "
                     f"{_signed(gaps.max() if len(gaps) else np.nan)} / {_signed(gaps.median() if len(gaps) else np.nan)}秒, "
                     f"上回った件数 {int(approx['beat_higher_class_time_adjusted'].fillna(0).sum())}/{len(gaps)}")
    z = race.get("race_level_vs_class")
    lines.append(f"クラス基準時計に対するz-score(過去同条件): {_signed(z)}")
    top3 = horses[horses["finish"].between(1, 3)]["absolute_speed_figure"].tolist()
    lines.append("上位3頭の絶対時計指数: " + (" / ".join(_signed(v) for v in top3) + " 秒" if top3 else "-"))
    lines.append(f"時計水準: {level_text(race_s)}")
    lines.append(f"馬場差(回顧用, 対象レース除外): {_signed(race['track_variant_review_s'])}秒 ±{_signed(race['track_variant_review_unc_s'], 2).lstrip('+')} "
                 f"(参照{_int(race['track_variant_review_n'])}レース) / 予測用: {_signed(race['track_variant_pre_s'])}秒 "
                 f"(参照{_int(race['track_variant_pre_n'])}件)")
    lines.append(f"日内の馬場状態変化による加算分(回顧用の馬場差へ足す, 同日の他レースとの馬場状態コード差): {_signed(race.get('track_variant_time_s'))}秒")
    lines.append(f"基準時計 T_ref(クラス/アンカー): {fmt_time(race['ref_time_class_s'])} / {fmt_time(race['ref_time_anchor_s'])}, "
                 f"時計の信頼度 {_signed(race['race_time_reliability']).lstrip('+')}, モデル {feature_version}")

    laps = json.loads(race["laps_json"]) if race.get("laps_json") else []
    zs = json.loads(race["section_z_json"]) if race.get("section_z_json") else []
    lines += ["", "## ラップ(先頭馬の区間タイム。全馬の個別ラップではない)",
              "区間: " + " - ".join(f"{v:.1f}" for v in laps),
              "z値 : " + " ".join("-" if v is None else f"{v:+.1f}" for v in zs),
              f"序盤z {_signed(race['early_pace_z'])} / 中盤z {_signed(race['middle_pace_z'])} / 終盤z {_signed(race['late_pace_z'])}, "
              f"中盤緩み {_signed(race['mid_relaxation_mps'])} m/s, 終盤再加速 {_signed(race['late_reacceleration_mps'])} m/s, "
              f"終盤失速 {_signed(race['late_deceleration_mps'])} m/s, 持続区間 {_int(race['long_spurt_m'])}m, 異常度 {_signed(race['pace_anomaly_score']).lstrip('+')}",
              f"基準ラップ品質: {race['lap_quality']}, データ品質: {race['data_quality']}"]
    lines += ["", "## 全馬の回顧", "着 | 馬 | 時計 | 補正時計 | 絶対指数 | 斤量 | 斤量補正指数(55kg) | クラス内指数 | 上がり | 上がり(場内差) | 初角→最終角 | 不利",
              "---|---|---|---|---|---|---|---|---|---|---|---"]
    for _, h in horses.iterrows():
        lines.append(" | ".join([
            str(_int(h["finish"])), f"{_int(h['umaban'])} {h['horse_name']}", fmt_time(h["raw_time_seconds"]), fmt_time(h["adjusted_time_seconds"]),
            _signed(h["absolute_speed_figure"]), _num(h["weight_carried_kg"], 1), _signed(h["absolute_speed_figure_w55"]),
            _signed(h["relative_to_class_figure"]), _num(h["last3f_sec"], 1),
            _signed(h["late_speed_vs_field_s"], 1),
            f"{_num(h['first_corner_relative_position'])}→{_num(h['last_corner_relative_position'])}",
            "未取得" if pd.isna(h["incident_count"]) else str(_int(h["incident_count"]))]))
    if n_cmp or len(approx):
        comparisons = pd.concat([comparisons, approx], ignore_index=True)
        lines += ["", "## 比較レース(上位クラス)", "比較先 | 範囲 | 一致 | 日差 | 実測差 | 補正後差 | 品質"]
        lines += [f"{c.comparison_race_id} ({CLASS_JA.get(c.comparison_class, c.comparison_class)}) | {SCOPE_JA[c.comparison_scope]} | "
                  f"{c.condition_match_level} | {c.days_apart} | {_signed(c.raw_gap_s)} | {_signed(c.adjusted_gap_s)} | {c.comparison_quality:.2f}"
                  for c in comparisons.itertuples()]
    lines += ["", "注: 正=速い。不利情報DBは未接続のため不利は「未取得」(0ではない)。補正は推定値で、馬場・展開・斤量の不確実性を含む。"]
    return "\n".join(lines)


def _int(value) -> str:
    return "-" if value is None or pd.isna(value) else str(int(value))


def _num(value, digits: int = 2) -> str:
    return "-" if value is None or pd.isna(value) else f"{float(value):.{digits}f}"


def horse_review(horse_id: str, race_id: str, db_path: Path = DEFAULT_REVIEW_DB, feature_version: str = FEATURE_VERSION) -> Dict:
    """指定レースでの馬の回顧と、そのレース直前時点の能力プロファイル(リークなし)をJSONで返す。"""
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        run = _query(connection, "SELECT * FROM review_horse_race_features WHERE race_id=? AND horse_id=? AND feature_version=?",
                     (race_id, horse_id, feature_version))
        profile = _query(connection, "SELECT * FROM review_horse_pre_race_profiles WHERE race_id=? AND horse_id=?", (race_id, horse_id))
    finally:
        connection.close()
    if run.empty:
        raise KeyError(f"horse {horse_id} not found in race {race_id}")
    record = {k: (None if pd.isna(v) else v) for k, v in run.iloc[0].to_dict().items()}
    return {"race_id": race_id, "horse_id": horse_id, "review": record,
            "pre_race_profile": None if profile.empty else {k: (None if pd.isna(v) else v) for k, v in profile.iloc[0].to_dict().items()},
            "notes": ["review_adjusted_performance は不利秒数が未校正のため performance_seconds と同値", "適性5軸は予想の説明力が小さい(docs/review_model_validation.md)。0 = 履歴なし/平均"]}
