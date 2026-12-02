"""同日・同一週末・同一開催の完全同条件での勝ち時計比較(仕様4.3-A/C/D)。

完全同条件 = 同じ競馬場・芝/ダ・距離・内外回り(TrackCD)。異距離・異コースの勝ち時計は秒のまま直接比較しない。
  A0 same_day     : 同日・コース区分(CourseKubunCD)も一致
  A1 same_weekend : 同一開催で2日以内・コース区分一致(土日・3連休は馬場が変わり得るので馬場差補正を併記)
  A2 same_meeting : 同一開催内(コース区分は不問、provenanceに一致可否)
  A3 approx_distance: 同一開催・同じ芝ダで距離が違う(1〜APPROX_MAX_DISTANCE_DIFF_M m差)。基準時計の比で対象の距離へ換算して比較する
                    (`build_approx_distance_comparisons`)。実測の時計差は定義できないので raw_gap_s は NULL、補正差だけを出す
A4(過去同条件)はペア列挙しない。A4 は race_level_vs_class(クラス基準時計に対するz)で表す。

上位クラスとの時計差(正 = 対象の勝ち時計の方が速い):
  raw_gap_s      = T_raw(comparison winner) - T_raw(target winner)          観測事実
  adjusted_gap_s = T_norm(comparison winner) - T_norm(target winner)        馬場差補正後の推定値
馬場差は「対象・比較の2レースを除いた」その日の残差から推定する(循環参照の防止)。
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from raceverse.review.lap_reference import course_key
from raceverse.review.speed_figure import DayGroups, day_key, day_variant_excluding

SCOPE_QUALITY = {"A0": 1.0, "A1": 0.8, "A2": 0.6, "A3": 0.5}
APPROX_MAX_DISTANCE_DIFF_M = 400
APPROX_DISTANCE_SCALE_M = 400.0
VARIANT_UNC_SCALE_S = 0.30


def adjusted_gap(raw_target_s: float, raw_comparison_s: float, variant_target_s: float, variant_comparison_s: float) -> float:
    """T_norm = T_raw - variant_s。例: 土曜1:58.6(variant 0)、日曜1:59.0(日曜は0.2秒速い馬場 = variant -0.2) -> +0.60。"""
    return (raw_comparison_s - variant_comparison_s) - (raw_target_s - variant_target_s)


def comparison_quality(level: str, variant_unc_s: float, kubun_match: bool, days_apart: int) -> float:
    base = SCOPE_QUALITY[level]
    unc_factor = 1.0 / (1.0 + (variant_unc_s / VARIANT_UNC_SCALE_S if np.isfinite(variant_unc_s) else 3.0))
    return float(base * unc_factor * (1.0 if kubun_match else 0.8) / (1.0 + 0.02 * days_apart))


def approx_adjusted_gap(raw_target_s: float, raw_comparison_s: float, variant_target_s: float, variant_comparison_s: float,
                        anchor_target_s: float, anchor_comparison_s: float) -> float:
    """距離が違う2レースの補正差。比較先の補正済み時計を、同コースの基準時計(アンカー)の比で対象の距離へ換算してから引く。"""
    converted = (raw_comparison_s - variant_comparison_s) * (anchor_target_s / anchor_comparison_s)
    return converted - (raw_target_s - variant_target_s)


def _scope_level(days_apart: int, same_meeting: bool, kubun_match: bool) -> Optional[Dict[str, str]]:
    if days_apart == 0 and kubun_match:
        return {"scope": "same_day", "level": "A0"}
    if same_meeting and days_apart <= 2 and kubun_match:
        return {"scope": "same_weekend", "level": "A1"}
    if same_meeting:
        return {"scope": "same_meeting", "level": "A2"}
    return None


def build_time_comparisons(races: pd.DataFrame, race_ref: pd.DataFrame, lap_features: pd.DataFrame, groups: DayGroups,
                           feature_version: str) -> pd.DataFrame:
    meta = races.merge(race_ref[["race_id", "ref_time_class_s"]], on="race_id", how="left")
    meta = meta.merge(lap_features[["race_id", "early_pace_z", "late_pace_z", "mid_relaxation_mps"]], on="race_id", how="left")
    meta["course_key"] = course_key(meta).to_numpy()
    meta = meta[meta["win_time_sec"].notna() & meta["class_rank"].notna() & meta["ref_time_class_s"].notna()]
    rows: List[Dict] = []
    for _, same_course in meta.groupby(["meet_id", "course_key"], sort=False):
        if same_course["class_rank"].nunique() < 2:
            continue
        records = same_course.to_dict("records")
        for target in records:
            for comparison in records:
                if comparison["class_rank"] <= target["class_rank"]:
                    continue
                days_apart = int(abs((comparison["date"] - target["date"]).days))
                kubun_match = str(target["course_kubun"]) == str(comparison["course_kubun"])
                scope = _scope_level(days_apart, True, kubun_match)
                key_t = day_key(target["date"], target["track"], target["surface"])
                key_c = day_key(comparison["date"], comparison["track"], comparison["surface"])
                exclude = (target["race_id"], comparison["race_id"])
                v_t, u_t, n_t = day_variant_excluding(groups, key_t, exclude)
                v_c, u_c, n_c = day_variant_excluding(groups, key_c, exclude)
                variant_t = target["ref_time_class_s"] * np.expm1(v_t) if np.isfinite(v_t) else np.nan
                variant_c = comparison["ref_time_class_s"] * np.expm1(v_c) if np.isfinite(v_c) else np.nan
                raw_gap = comparison["win_time_sec"] - target["win_time_sec"]
                adj_gap = adjusted_gap(target["win_time_sec"], comparison["win_time_sec"], variant_t, variant_c) \
                    if np.isfinite(variant_t) and np.isfinite(variant_c) else np.nan
                unc = float(np.sqrt(np.nansum([(target["ref_time_class_s"] * u_t) ** 2, (comparison["ref_time_class_s"] * u_c) ** 2])))
                provenance = {
                    "course_kubun_match": kubun_match, "same_day_variant_n": [int(n_t), int(n_c)],
                    "age_cond": [target["age_cond"], comparison["age_cond"]],
                    "graded_involved": bool(target["is_graded"] or comparison["is_graded"]),
                    "early_pace_z": [_f(target["early_pace_z"]), _f(comparison["early_pace_z"])],
                    "late_pace_z": [_f(target["late_pace_z"]), _f(comparison["late_pace_z"])],
                    "mid_relaxation_mps": [_f(target["mid_relaxation_mps"]), _f(comparison["mid_relaxation_mps"])],
                    "going": [int(target["going"]), int(comparison["going"])],
                    "caution": "上位クラスが超スロー、または斤量・年齢条件が異なる場合、時計差=能力差とは限らない",
                }
                rows.append({
                    "target_race_id": target["race_id"], "comparison_race_id": comparison["race_id"],
                    "feature_version": feature_version, "comparison_scope": scope["scope"],
                    "condition_match_level": scope["level"], "target_class": target["class_label"],
                    "comparison_class": comparison["class_label"], "days_apart": days_apart,
                    "target_winner_time_s": target["win_time_sec"], "comparison_winner_time_s": comparison["win_time_sec"],
                    "raw_gap_s": raw_gap, "adjusted_gap_s": adj_gap, "variant_target_s": variant_t,
                    "variant_comparison_s": variant_c, "variant_uncertainty_s": unc,
                    "beat_higher_class_time": int(raw_gap > 0),
                    "beat_higher_class_time_adjusted": (int(adj_gap > 0) if np.isfinite(adj_gap) else None),
                    "comparison_quality": comparison_quality(scope["level"], unc, kubun_match, days_apart),
                    "provenance_json": json.dumps(provenance, ensure_ascii=False),
                })
    return pd.DataFrame(rows)


def _f(value) -> Optional[float]:
    return None if value is None or not np.isfinite(value) else float(value)


AGG_COLUMNS = ["race_id", "upper_class_comparison_count", "beat_higher_class_time_count", "beat_higher_class_time_rate",
               "best_upper_class_gap_s", "median_upper_class_gap_s", "best_upper_class_adjusted_gap_s",
               "median_upper_class_adjusted_gap_s", "beat_higher_class_time_adjusted_count",
               "direct_comparison_count", "direct_beat_count", "direct_best_adjusted_gap_s"]


def aggregate_upper_class(comparisons: pd.DataFrame) -> pd.DataFrame:
    """対象レースごとの集計。最も都合のよい比較だけを選ばず、件数・中央値・最大を併記する。

    direct_* は A0/A1(同日・同一週末でコース区分も一致)だけの集計。A2(同一開催の別週)は馬場変化・時期差が大きく別扱い。
    A3(近似距離)はこれらの列に含めない(`aggregate_approx_distance` で別集計)。
    """
    comparisons = comparisons[comparisons["condition_match_level"] != "A3"] if not comparisons.empty else comparisons
    if comparisons.empty:
        return pd.DataFrame(columns=AGG_COLUMNS)
    grouped = comparisons.groupby("target_race_id")
    out = grouped.agg(
        upper_class_comparison_count=("comparison_race_id", "size"),
        beat_higher_class_time_count=("beat_higher_class_time", "sum"),
        best_upper_class_gap_s=("raw_gap_s", "max"),
        median_upper_class_gap_s=("raw_gap_s", "median"),
        best_upper_class_adjusted_gap_s=("adjusted_gap_s", "max"),
        median_upper_class_adjusted_gap_s=("adjusted_gap_s", "median"),
        beat_higher_class_time_adjusted_count=("beat_higher_class_time_adjusted", "sum"),
    ).reset_index().rename(columns={"target_race_id": "race_id"})
    out["beat_higher_class_time_rate"] = out["beat_higher_class_time_count"] / out["upper_class_comparison_count"]
    direct = comparisons[comparisons["condition_match_level"].isin(["A0", "A1"])]
    direct_agg = direct.groupby("target_race_id").agg(
        direct_comparison_count=("comparison_race_id", "size"), direct_beat_count=("beat_higher_class_time", "sum"),
        direct_best_adjusted_gap_s=("adjusted_gap_s", "max")).reset_index().rename(columns={"target_race_id": "race_id"})
    out = out.merge(direct_agg, on="race_id", how="left")
    out[["direct_comparison_count", "direct_beat_count"]] = out[["direct_comparison_count", "direct_beat_count"]].fillna(0)
    return out[AGG_COLUMNS]


APPROX_COLUMNS = ["race_id", "approx_distance_comparison_count", "approx_distance_beat_adjusted_count", "approx_distance_best_adjusted_gap_s",
                  "approx_distance_median_adjusted_gap_s"]


def build_approx_distance_comparisons(races: pd.DataFrame, race_ref: pd.DataFrame, lap_features: pd.DataFrame, groups: DayGroups,
                                      feature_version: str) -> pd.DataFrame:
    """A3: 同一開催・同じ芝ダで距離が違う(差 1〜APPROX_MAX_DISTANCE_DIFF_M m)下位クラス→上位クラスの比較。

    換算は基準時計(アンカー)の比のみ。距離でラップ配分(序盤・終盤)が違うため A0〜A2 より不確実で、quality を 1/(1+距離差/400) で下げる。
    """
    meta = races.merge(race_ref[["race_id", "ref_time_class_s", "ref_time_anchor_s"]], on="race_id", how="left")
    meta = meta.merge(lap_features[["race_id", "early_pace_z", "late_pace_z", "mid_relaxation_mps"]], on="race_id", how="left")
    meta["course_key"] = course_key(meta).to_numpy()
    meta = meta[meta["win_time_sec"].notna() & meta["class_rank"].notna() & meta["ref_time_class_s"].notna()
                & meta["ref_time_anchor_s"].notna()]
    rows: List[Dict] = []
    for _, same_surface in meta.groupby(["meet_id", "surface"], sort=False):
        if same_surface["class_rank"].nunique() < 2 or same_surface["distance_m"].nunique() < 2:
            continue
        records = same_surface.to_dict("records")
        for target in records:
            for comparison in records:
                distance_diff = int(abs(comparison["distance_m"] - target["distance_m"]))
                if comparison["class_rank"] <= target["class_rank"] or not 0 < distance_diff <= APPROX_MAX_DISTANCE_DIFF_M:
                    continue
                days_apart = int(abs((comparison["date"] - target["date"]).days))
                kubun_match = str(target["course_kubun"]) == str(comparison["course_kubun"])
                exclude = (target["race_id"], comparison["race_id"])
                v_t, u_t, n_t = day_variant_excluding(groups, day_key(target["date"], target["track"], target["surface"]), exclude)
                v_c, u_c, n_c = day_variant_excluding(groups, day_key(comparison["date"], comparison["track"], comparison["surface"]), exclude)
                variant_t = target["ref_time_class_s"] * np.expm1(v_t) if np.isfinite(v_t) else np.nan
                variant_c = comparison["ref_time_class_s"] * np.expm1(v_c) if np.isfinite(v_c) else np.nan
                adj_gap = approx_adjusted_gap(target["win_time_sec"], comparison["win_time_sec"], variant_t, variant_c,
                                              target["ref_time_anchor_s"], comparison["ref_time_anchor_s"]) \
                    if np.isfinite(variant_t) and np.isfinite(variant_c) else np.nan
                unc = float(np.sqrt(np.nansum([(target["ref_time_class_s"] * u_t) ** 2, (comparison["ref_time_class_s"] * u_c) ** 2])))
                quality = comparison_quality("A3", unc, kubun_match, days_apart) / (1.0 + distance_diff / APPROX_DISTANCE_SCALE_M)
                provenance = {
                    "distance_m": [int(target["distance_m"]), int(comparison["distance_m"])], "distance_diff_m": distance_diff,
                    "conversion": "anchor_reference_time_ratio", "course_kubun_match": kubun_match,
                    "layout_match": str(target["track_cd"]) == str(comparison["track_cd"]),
                    "same_day_variant_n": [int(n_t), int(n_c)], "age_cond": [target["age_cond"], comparison["age_cond"]],
                    "graded_involved": bool(target["is_graded"] or comparison["is_graded"]),
                    "early_pace_z": [_f(target["early_pace_z"]), _f(comparison["early_pace_z"])],
                    "late_pace_z": [_f(target["late_pace_z"]), _f(comparison["late_pace_z"])],
                    "caution": "距離換算は基準時計の比だけ。距離でラップ配分が違うため、時計差=能力差とは限らない",
                }
                rows.append({
                    "target_race_id": target["race_id"], "comparison_race_id": comparison["race_id"],
                    "feature_version": feature_version, "comparison_scope": "approx_distance", "condition_match_level": "A3",
                    "target_class": target["class_label"], "comparison_class": comparison["class_label"], "days_apart": days_apart,
                    "target_winner_time_s": target["win_time_sec"], "comparison_winner_time_s": comparison["win_time_sec"],
                    "raw_gap_s": np.nan, "adjusted_gap_s": adj_gap, "variant_target_s": variant_t, "variant_comparison_s": variant_c,
                    "variant_uncertainty_s": unc, "beat_higher_class_time": None,
                    "beat_higher_class_time_adjusted": (int(adj_gap > 0) if np.isfinite(adj_gap) else None),
                    "comparison_quality": quality, "provenance_json": json.dumps(provenance, ensure_ascii=False),
                })
    return pd.DataFrame(rows)


def aggregate_approx_distance(comparisons: pd.DataFrame) -> pd.DataFrame:
    """A3 だけの対象レース別集計(補正差のみ。実測の時計差は無い)。"""
    approx = comparisons[comparisons["condition_match_level"] == "A3"] if not comparisons.empty else comparisons
    if approx.empty:
        return pd.DataFrame(columns=APPROX_COLUMNS)
    out = approx.groupby("target_race_id").agg(
        approx_distance_comparison_count=("comparison_race_id", "size"),
        approx_distance_beat_adjusted_count=("beat_higher_class_time_adjusted", "sum"),
        approx_distance_best_adjusted_gap_s=("adjusted_gap_s", "max"),
        approx_distance_median_adjusted_gap_s=("adjusted_gap_s", "median"),
    ).reset_index().rename(columns={"target_race_id": "race_id"})
    return out[APPROX_COLUMNS]
