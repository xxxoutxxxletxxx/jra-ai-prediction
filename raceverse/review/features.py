"""予想側へ渡す回顧特徴(事前特徴)。対象レースより前の走の回顧結果だけから作る(仕様6: 回顧と予想の分離)。

対象レース自身の review_race_features / review_horse_race_features は一切使わない。各列は「その馬の直前走(shift)」か、
過去走だけで作った能力プロファイル(review_horse_pre_race_profiles)。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from raceverse.review import FEATURE_VERSION
from raceverse.review.aptitude import AXES, DISTANCE_BANDS, GOING_GROUPS, distance_band, going_group
from raceverse.review.store import DEFAULT_REVIEW_DB

PRE_RACE_COLUMNS = [
    "rv_base_ability", "rv_base_uncertainty", "rv_effective_races", "rv_observed_skill",
    "rv_early_position_ability", "rv_late_speed_ability",
    "rv_last1_abs_fig", "rv_last2_abs_fig", "rv_last3_abs_fig", "rv_best3_abs_fig", "rv_mean3_abs_fig",
    "rv_last1_rel_fig", "rv_last1_speed_z", "rv_last1_race_level_z", "rv_last1_race_top3_abs",
    "rv_last1_direct_beat", "rv_last1_direct_best_adj_gap", "rv_last1_late_vs_field", "rv_last1_position_gain",
    "rv_last1_early_pace_z", "rv_last1_late_pace_z", "rv_last1_speed_unc",
]
# v2: 斤量補正・適性。今走で既に分かっている条件(距離・馬場状態コード・負担重量)と、過去走だけから作った値だけを使う。
V2_COLUMNS = [
    "rv_last1_abs_fig_w55", "rv_mean3_abs_fig_w55", "rv_base_ability_w55", "rv_last1_weight_adj", "rv_weight_adj_today",
    "rv_dist_apt", "rv_dist_apt_n", "rv_going_apt", "rv_going_apt_n",
    "rv_apt_early_pace", "rv_apt_late_accel", "rv_apt_long_spurt", "rv_apt_decel", "rv_apt_pace_change",
]
ALL_COLUMNS = PRE_RACE_COLUMNS + V2_COLUMNS
# 本番へ渡す組(馬場適性は当日の馬場状態コードを使うため除く。ablation で影響が有意でないことを確認: docs/review_model_validation.md)
PRODUCTION_COLUMNS = PRE_RACE_COLUMNS + [c for c in V2_COLUMNS if not c.startswith("rv_going_apt")]
FIG_CLIP = (-8.0, 6.0)
APT_AXIS_COLUMNS = dict(zip(AXES, ["rv_apt_early_pace", "rv_apt_late_accel", "rv_apt_long_spurt", "rv_apt_decel", "rv_apt_pace_change"]))


def _lookup(texts: np.ndarray, indices: np.ndarray, names: Sequence[str]):
    """区分別JSON({"区分": {"aptitude": 値, "n": 重み}})から今走の区分の値を引く。履歴の無い区分は (0.0, 0.0)。"""
    value, weight = np.zeros(len(texts)), np.zeros(len(texts))
    cache: dict = {}
    for i, (text, index) in enumerate(zip(texts, indices)):
        if not isinstance(text, str) or index < 0:
            continue
        parsed = cache.get(text)
        if parsed is None:
            parsed = cache[text] = json.loads(text)
        entry = parsed.get(names[int(index)])
        if entry:
            value[i], weight[i] = entry["aptitude"], entry["n"]
    return value, weight


def build_pre_race_features(db_path: Path = DEFAULT_REVIEW_DB, feature_version: str = FEATURE_VERSION,
                            columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """columns を省略すると v1 の PRE_RACE_COLUMNS(従来どおり)。ALL_COLUMNS で v2 を含める。"""
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        horse = pd.read_sql_query(
            "SELECT race_id, horse_id, absolute_speed_figure, relative_to_class_figure, speed_z, speed_figure_uncertainty, "
            "late_speed_vs_field_s, position_gain, absolute_speed_figure_w55, weight_adjustment_s FROM review_horse_race_features "
            "WHERE feature_version=?", connection, params=(feature_version,))
        race = pd.read_sql_query(
            "SELECT race_id, race_date, race_level_vs_class, race_top3_absolute_speed_mean, direct_beat_count, "
            "direct_best_adjusted_gap_s, early_pace_z, late_pace_z, distance_m, surface, going FROM review_race_features WHERE feature_version=?", connection, params=(feature_version,))
        profile = pd.read_sql_query(
            "SELECT race_id, horse_id, base_ability_seconds, base_uncertainty_seconds, effective_race_count, observed_skill_seconds, "
            "early_position_ability, late_speed_ability, base_ability_w55_seconds, early_pace_tolerance, late_acceleration_affinity, "
            "long_spurt_affinity, deceleration_resistance, pace_change_affinity, distance_aptitude_json, going_aptitude_json "
            "FROM review_horse_pre_race_profiles", connection)
    finally:
        connection.close()
    return pre_race_features_from_frames(horse, race, profile, columns)


def pre_race_features_from_outputs(outputs, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """`build_review` の出力(ReviewOutputs)から、DBへ保存せずに事前特徴を作る。"""
    return pre_race_features_from_frames(outputs.horse_features, outputs.race_features, outputs.pre_race_profiles, columns)


def pre_race_features_from_frames(horse: pd.DataFrame, race: pd.DataFrame, profile: pd.DataFrame,
                                  columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """回顧テーブル(horse: 馬×レース / race: レース / profile: 走ごとの事前プロファイル)から事前特徴を作る。
    DBを経由しない呼び出し(本番の出馬表つき一括構築)でも同じコードを使う。"""
    runs = horse.merge(race, on="race_id", how="left").sort_values(["horse_id", "race_date", "race_id"]).reset_index(drop=True)
    fig = runs["absolute_speed_figure"].clip(*FIG_CLIP)
    grouped = fig.groupby(runs["horse_id"])
    out = runs[["race_id", "horse_id"]].copy()
    out["rv_last1_abs_fig"] = grouped.shift(1)
    out["rv_last2_abs_fig"] = grouped.shift(2)
    out["rv_last3_abs_fig"] = grouped.shift(3)
    last3 = pd.concat([out["rv_last1_abs_fig"], out["rv_last2_abs_fig"], out["rv_last3_abs_fig"]], axis=1)
    out["rv_best3_abs_fig"] = last3.max(axis=1)
    out["rv_mean3_abs_fig"] = last3.mean(axis=1)

    def prev(column: str) -> pd.Series:
        return runs.groupby("horse_id")[column].shift(1)

    out["rv_last1_rel_fig"] = prev("relative_to_class_figure").clip(*FIG_CLIP)
    out["rv_last1_speed_z"] = prev("speed_z").clip(-6, 6)
    out["rv_last1_race_level_z"] = prev("race_level_vs_class").clip(-4, 4)
    out["rv_last1_race_top3_abs"] = prev("race_top3_absolute_speed_mean").clip(*FIG_CLIP)
    out["rv_last1_direct_beat"] = (prev("direct_beat_count") > 0).astype(float).where(prev("direct_beat_count").notna())
    out["rv_last1_direct_best_adj_gap"] = prev("direct_best_adjusted_gap_s").clip(-5, 5)
    out["rv_last1_late_vs_field"] = prev("late_speed_vs_field_s").clip(-5, 5)
    out["rv_last1_position_gain"] = prev("position_gain")
    out["rv_last1_early_pace_z"] = prev("early_pace_z").clip(-4, 4)
    out["rv_last1_late_pace_z"] = prev("late_pace_z").clip(-4, 4)
    out["rv_last1_speed_unc"] = prev("speed_figure_uncertainty")
    fig_w55 = runs["absolute_speed_figure_w55"].clip(*FIG_CLIP)
    grouped_w55 = fig_w55.groupby(runs["horse_id"])
    out["rv_last1_abs_fig_w55"] = grouped_w55.shift(1)
    out["rv_mean3_abs_fig_w55"] = pd.concat([grouped_w55.shift(i) for i in (1, 2, 3)], axis=1).mean(axis=1)
    out["rv_last1_weight_adj"] = prev("weight_adjustment_s")
    out["rv_weight_adj_today"] = runs["weight_adjustment_s"]  # 今走の負担重量と過去だけで推定した係数による換算量(発走前に確定)
    out = out.merge(profile.rename(columns={
        "base_ability_seconds": "rv_base_ability", "base_uncertainty_seconds": "rv_base_uncertainty",
        "effective_race_count": "rv_effective_races", "observed_skill_seconds": "rv_observed_skill",
        "early_position_ability": "rv_early_position_ability", "late_speed_ability": "rv_late_speed_ability",
        "base_ability_w55_seconds": "rv_base_ability_w55", **APT_AXIS_COLUMNS}),
        on=["race_id", "horse_id"], how="left")
    # 距離・馬場適性は、今走の距離区分・馬場(コース条件。結果ではない)に合わせて、過去走だけのJSONから引く
    today = runs[["race_id", "horse_id", "distance_m", "surface", "going"]].merge(
        profile[["race_id", "horse_id", "distance_aptitude_json", "going_aptitude_json"]], on=["race_id", "horse_id"], how="left")
    today = out[["race_id", "horse_id"]].merge(today, on=["race_id", "horse_id"], how="left")
    out["rv_dist_apt"], out["rv_dist_apt_n"] = _lookup(
        today["distance_aptitude_json"].to_numpy(), distance_band(today["distance_m"]).astype(int), DISTANCE_BANDS)
    out["rv_going_apt"], out["rv_going_apt_n"] = _lookup(
        today["going_aptitude_json"].to_numpy(), going_group(today["surface"], today["going"]).astype(int), GOING_GROUPS)
    return out[["race_id", "horse_id"] + list(columns or PRE_RACE_COLUMNS)]
