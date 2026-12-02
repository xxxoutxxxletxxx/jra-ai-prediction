"""レース終了後に確定する回顧事実(走行位置の代理・距離ロス下限・進路不利の代理・内外バイアス)を馬×レースで作る。

ここで作る値は「そのレースの結果を使った回顧」であり、同じレースの予測には使わない。次走以降の予測には
`asof_features.py` が対象レース発走日より前の過去走だけを集約して渡す。

実測できないもの(= 欠損のまま保存し補完しない):
  corner_lane_1..4   内ラチからの絶対レーン(座標・映像データがDBに存在しない)
  traffic_incident_* 進路不利(不利・裁決DBが存在しない)
代理指標(列名に `proxy` / 接頭辞で区別):
  grp_*   通過順位原文の括弧(横並び馬群)内の内→外順位。馬群外の単独馬は絶対レーン不明のまま rank=1 とする(下限値)
  ed_*    lane下限からの距離ロスの下限(幾何近似 Δd = θ·Δr、θ=π/2・1レーン=1.0m は仮定。能力への確定加点には使わない)
  bx_*    包まれ/外振りの代理(括弧内の中間位置・最外位置)。実際の不利ではない
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice encountered")

from raceverse.inner_outer.corner_text import parse_corner_text

ROOT = Path(__file__).resolve().parents[2]
RACE_DB = ROOT / "data" / "raw" / "race.db"
OUT_DIR = ROOT / "data" / "cache" / "inner_outer"
KEY = ["idYear", "idMonthDay", "idJyoCD", "idKaiji", "idNichiji", "idRaceNum"]
HISTORY_START_YEAR = "2012"
PAIR_FIT_END = pd.Timestamp("2020-01-01")  # 係数の学習は評価開始(2021-09)より前だけ
LANE_WIDTH_M = 1.0   # 仮定: 1レーン分の外側=1.0m(感度は特徴量のスケールにのみ影響)
CORNER_ARC_RAD = np.pi / 2  # 仮定: 1コーナーの中心角
BIAS_SHRINK_K = 30.0
CORNERS = (1, 2, 3, 4)


def _load_raw() -> Tuple[pd.DataFrame, pd.DataFrame]:
    ra_cols = KEY + ["Kyori", "TrackCD", "SyussoTosu"] + [
        f"CornerInfo{i}{name}" for i in range(4) for name in ("Corner", "Syukaisu", "Jyuni")
    ]
    se_cols = KEY + ["Umaban", "Wakuban", "KettoNum", "KakuteiJyuni", "IJyoCD"]
    with sqlite3.connect(f"file:{RACE_DB}?mode=ro", uri=True) as connection:
        ra = pd.read_sql_query(
            f"SELECT {', '.join(ra_cols)} FROM NL_RA_RACE WHERE headDataKubun='7' AND idYear>='{HISTORY_START_YEAR}' "
            "AND idJyoCD BETWEEN '01' AND '10'", connection)
        se = pd.read_sql_query(
            f"SELECT {', '.join(se_cols)} FROM NL_SE_RACE_UMA WHERE headDataKubun='7' AND idYear>='{HISTORY_START_YEAR}' "
            "AND idJyoCD BETWEEN '01' AND '10'", connection)
    for frame in (ra, se):
        frame["race_id"] = frame[KEY].astype(str).agg("-".join, axis=1)
    ra = ra.drop_duplicates("race_id", keep="last")
    se = se.drop_duplicates(["race_id", "KettoNum"], keep="last")
    return ra, se


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _to_int(value) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _surface(track: pd.Series) -> pd.Series:
    code = _numeric(track)
    return pd.Series(np.select([code.between(10, 22), code.between(23, 29), code.between(51, 59)],
                               ["turf", "dirt", "jump"], default="unknown"), index=track.index)


def _race_corner_rows(ra_row) -> Dict[int, list]:
    """コーナー番号 -> 解析済み行。周回が複数あるコーナーは最後の周(後に記録された周)を採用する。"""
    result: Dict[int, list] = {}
    for slot in range(4):
        corner = _to_int(getattr(ra_row, f"CornerInfo{slot}Corner"))
        if corner not in CORNERS:
            continue
        parsed = parse_corner_text(getattr(ra_row, f"CornerInfo{slot}Jyuni"))
        if parsed:
            result[corner] = parsed
    return result


def parse_runs(ra: pd.DataFrame, se: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """馬×レースの馬群内順位表・横並びペア表・レース単位の解析状況を返す。"""
    se = se.copy()
    se["umaban"] = _numeric(se["Umaban"]).fillna(0).astype(int)
    lookup = {(r, u): k for r, u, k in zip(se["race_id"], se["umaban"], se["KettoNum"].astype(str))}
    rank_cols: Dict[Tuple[str, int], Dict[str, float]] = {}
    pair_rows: List[tuple] = []
    status_rows: List[dict] = []
    for ra_row in ra.itertuples(index=False):
        race_id = ra_row.race_id
        corner_rows = _race_corner_rows(ra_row)
        field = _to_int(ra_row.SyussoTosu)
        seen_pairs = set()
        unmatched = 0
        for corner in CORNERS:
            for item in corner_rows.get(corner, []):
                horse = lookup.get((race_id, item.umaban))
                if horse is None:
                    unmatched += 1
                    continue
                cell = rank_cols.setdefault((race_id, horse), {})
                cell[f"grp_rank_c{corner}"] = item.rank_in_row
                cell[f"grp_size_c{corner}"] = item.row_size
            groups: Dict[int, list] = {}
            for item in corner_rows.get(corner, []):
                groups.setdefault(item.row_index, []).append(item)
            for members in groups.values():
                ordered = sorted(members, key=lambda x: x.rank_in_row)
                for a in range(len(ordered)):
                    for b in range(a + 1, len(ordered)):
                        pair = (ordered[a].umaban, ordered[b].umaban)
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)
                        pair_rows.append((race_id, pair[0], pair[1], corner))
        status_rows.append({
            "race_id": race_id, "field_size": field, "corners_parsed": len(corner_rows),
            "corners_recorded": sum(
                1 for slot in range(4)
                if str(getattr(ra_row, f"CornerInfo{slot}Jyuni") or "").strip()
            ),
            "unmatched_horses": unmatched,
        })
    ranks = pd.DataFrame(
        [{"race_id": r, "horse_id": h, **v} for (r, h), v in rank_cols.items()]
    )
    pairs = pd.DataFrame(pair_rows, columns=["race_id", "inner_umaban", "outer_umaban", "first_corner"])
    return ranks, pairs, pd.DataFrame(status_rows)


def fit_pair_model(pairs: pd.DataFrame) -> Tuple[float, float]:
    """横並びペアで内側の馬が先着する確率 sigma(alpha + kappa*(能力差))。評価開始前のデータだけで推定する。"""
    from sklearn.linear_model import LogisticRegression

    train = pairs[pairs["date"] < PAIR_FIT_END].dropna(subset=["ability_diff", "inner_ahead"])
    model = LogisticRegression(C=1e6, max_iter=500)
    model.fit(train[["ability_diff"]].to_numpy(), train["inner_ahead"].to_numpy(dtype=int))
    return float(model.intercept_[0]), float(model.coef_[0][0])


def race_day_bias(pairs: pd.DataFrame, alpha: float, kappa: float) -> pd.DataFrame:
    """開催日×競馬場×芝ダごとの内外バイアス(正=その日は通常より内側が有利)。ペア残差を縮約して求める。"""
    use = pairs.dropna(subset=["ability_diff", "inner_ahead"]).copy()
    expected = 1.0 / (1.0 + np.exp(-(alpha + kappa * use["ability_diff"].to_numpy())))
    use["residual"] = use["inner_ahead"].to_numpy(dtype=float) - expected
    grouped = use.groupby(["date", "idJyoCD", "surface"]).agg(
        pair_sum=("residual", "sum"), track_bias_sample_size=("residual", "size")
    ).reset_index()
    n = grouped["track_bias_sample_size"].to_numpy(dtype=float)
    grouped["track_bias_inner_outer"] = grouped["pair_sum"] / (n + BIAS_SHRINK_K)
    grouped["track_bias_confidence"] = n / (n + BIAS_SHRINK_K)
    return grouped.drop(columns="pair_sum")


def _lane_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """括弧内順位から、走行位置の代理・距離ロス下限・進路不利の代理を馬単位で作る。"""
    out = frame
    rel_cols, ed_cols = [], []
    for c in CORNERS:
        rank, size = out.get(f"grp_rank_c{c}"), out.get(f"grp_size_c{c}")
        if rank is None:
            for name in ("rel", "outer", "ed", "boxed", "wide"):
                out[f"grp_{name}_c{c}"] = np.nan
            rel_cols.append(f"grp_rel_c{c}")
            ed_cols.append(f"grp_ed_c{c}")
            continue
        out[f"grp_rel_c{c}"] = np.where(size >= 2, (rank - 1) / np.maximum(size - 1, 1), np.nan)
        out[f"grp_outer_c{c}"] = size - rank
        out[f"grp_ed_c{c}"] = CORNER_ARC_RAD * (rank - 1) * LANE_WIDTH_M
        out[f"grp_boxed_c{c}"] = np.where(rank.isna(), np.nan, ((rank > 1) & (rank < size) & (size >= 3)).astype(float))
        out[f"grp_wide_c{c}"] = np.where(rank.isna(), np.nan, ((rank == size) & (size >= 3)).astype(float))
        rel_cols.append(f"grp_rel_c{c}")
        ed_cols.append(f"grp_ed_c{c}")
    rank_matrix = out[[f"grp_rank_c{c}" for c in CORNERS if f"grp_rank_c{c}" in out]].to_numpy(dtype=float)
    out["grp_lane_lb_mean"] = np.nanmean(rank_matrix, axis=1) if rank_matrix.size else np.nan
    out["grp_lane_lb_max"] = np.nanmax(rank_matrix, axis=1) if rank_matrix.size else np.nan
    out["grp_shift_c34"] = out["grp_rel_c4"] - out["grp_rel_c3"]
    ed_matrix = out[ed_cols].to_numpy(dtype=float)
    out["ed_total_lb_m"] = np.where(np.isfinite(ed_matrix).any(axis=1), np.nansum(ed_matrix, axis=1), np.nan)
    out["ed_c34_lb_m"] = np.where(
        np.isfinite(out[["grp_ed_c3", "grp_ed_c4"]].to_numpy(dtype=float)).any(axis=1),
        np.nansum(out[["grp_ed_c3", "grp_ed_c4"]].to_numpy(dtype=float), axis=1), np.nan)
    race_mean = out.groupby("race_id")["ed_total_lb_m"].transform("mean")
    out["ed_rel_lb_m"] = out["ed_total_lb_m"] - race_mean
    boxed = out[[f"grp_boxed_c{c}" for c in CORNERS]].to_numpy(dtype=float)
    out["bx_frac_proxy"] = np.where(np.isfinite(boxed).any(axis=1), np.nanmean(np.where(np.isfinite(boxed), boxed, np.nan), axis=1), np.nan)
    rel_matrix = out[rel_cols].to_numpy(dtype=float)
    side = 1.0 - 2.0 * rel_matrix
    out["side_grp"] = np.where(np.isfinite(side).any(axis=1), np.nanmean(side, axis=1), np.nan)
    return out


def build_run_facts() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """全JRA平地出走の回顧事実、レース状況表、日別バイアス表、ペアモデル係数を作る。"""
    ra, se = _load_raw()
    ra["surface"] = _surface(ra["TrackCD"])
    ra = ra[ra["surface"].isin(["turf", "dirt"])].copy()
    se = se[se["race_id"].isin(set(ra["race_id"]))].copy()
    ranks, pairs, status = parse_runs(ra, se)

    se["horse_id"] = se["KettoNum"].astype(str)
    se["finish"] = _numeric(se["KakuteiJyuni"]).fillna(0).astype(int)
    se["umaban"] = _numeric(se["Umaban"]).fillna(0).astype(int)
    se["wakuban"] = _numeric(se["Wakuban"]).fillna(0).astype(int)
    race_info = ra[["race_id", "surface", "idYear", "idMonthDay", "idJyoCD", "Kyori"]].copy()
    race_info["date"] = pd.to_datetime(race_info["idYear"] + race_info["idMonthDay"], format="%Y%m%d", errors="coerce")
    runs = se[["race_id", "horse_id", "umaban", "wakuban", "finish"]].merge(race_info, on="race_id", how="inner")
    runs["field_size"] = runs.groupby("race_id")["horse_id"].transform("size")
    runs["gate_rel"] = np.where(runs["field_size"] > 1, (runs["umaban"] - 1) / np.maximum(runs["field_size"] - 1, 1), np.nan)
    runs["side_gate"] = 1.0 - 2.0 * runs["gate_rel"]
    runs = runs.merge(ranks, on=["race_id", "horse_id"], how="left")
    for c in CORNERS:
        for name in ("rank", "size"):
            col = f"grp_{name}_c{c}"
            if col not in runs:
                runs[col] = np.nan
    runs = _lane_columns(runs)

    ability = _ability_table()
    runs = runs.merge(ability, on=["race_id", "horse_id"], how="left")
    pair_frame = _pair_frame(pairs, runs)
    alpha, kappa = fit_pair_model(pair_frame)
    bias = race_day_bias(pair_frame, alpha, kappa)
    runs = runs.merge(bias, on=["date", "idJyoCD", "surface"], how="left")
    runs["benefit_grp"] = runs["track_bias_inner_outer"] * runs["side_grp"]
    runs["benefit_gate"] = runs["track_bias_inner_outer"] * runs["side_gate"]
    meta = {"pair_alpha": alpha, "pair_kappa": kappa, "pair_fit_end": str(PAIR_FIT_END.date()),
            "lane_width_m": LANE_WIDTH_M, "corner_arc_rad": float(CORNER_ARC_RAD), "bias_shrink_k": BIAS_SHRINK_K,
            "pairs_total": int(len(pair_frame)), "pairs_with_ability": int(pair_frame["ability_diff"].notna().sum())}
    return runs, status, bias, meta


def _ability_table() -> pd.DataFrame:
    from raceverse.review.features import build_pre_race_features

    table = build_pre_race_features(columns=["rv_base_ability"])
    return table[["race_id", "horse_id", "rv_base_ability"]]


def _pair_frame(pairs: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    base = runs[["race_id", "umaban", "horse_id", "finish", "rv_base_ability", "date", "idJyoCD", "surface"]]
    inner = base.rename(columns={"umaban": "inner_umaban", "horse_id": "inner_id", "finish": "inner_finish", "rv_base_ability": "inner_ab"})
    outer = base[["race_id", "umaban", "horse_id", "finish", "rv_base_ability"]].rename(
        columns={"umaban": "outer_umaban", "horse_id": "outer_id", "finish": "outer_finish", "rv_base_ability": "outer_ab"})
    merged = pairs.merge(inner, on=["race_id", "inner_umaban"], how="inner").merge(outer, on=["race_id", "outer_umaban"], how="inner")
    merged = merged[(merged["inner_finish"] > 0) & (merged["outer_finish"] > 0) & (merged["inner_finish"] != merged["outer_finish"])].copy()
    merged["inner_ahead"] = (merged["inner_finish"] < merged["outer_finish"]).astype(int)
    merged["ability_diff"] = merged["inner_ab"] - merged["outer_ab"]
    return merged[["race_id", "date", "idJyoCD", "surface", "first_corner", "inner_id", "outer_id", "inner_ahead", "ability_diff"]]
