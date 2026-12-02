"""回顧基盤の構築パイプライン: 読み込み → ラップ形状 → 時計指数/馬場差 → 同開催比較 → 位置/上がり/不利 → プロファイル → 保存。"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from raceverse.config import DEFAULT_DB
from raceverse.review import FEATURE_VERSION
from raceverse.review.adapters import ReviewData, load_review_data
from raceverse.review.horse_db import build_horse_ability_db
from raceverse.review.incident_normalizer import incident_features, normalize_incidents
from raceverse.review.aptitude import aptitude_snapshot, pre_race_aptitudes, prepare_aptitude_inputs
from raceverse.review.intraday_variant import intraday_variants
from raceverse.review.lap_reference import build_section_table, standardize_sections
from raceverse.review.performance import assemble_horse_race_review, late_speed_features
from raceverse.review.position_analyzer import build_race_congestion, horse_positions, position_vs_gate_residual
from raceverse.review.profile_model import ProfileParams, pre_race_profiles, snapshot_at
from raceverse.review.race_analyzer import build_race_lap_features
from raceverse.review.race_time_comparison import (aggregate_approx_distance, aggregate_upper_class, build_approx_distance_comparisons,
                                                   build_time_comparisons)
from raceverse.review.speed_figure import (build_day_groups, horse_speed_figures, race_level_features, race_reference_table)
from raceverse.review.store import DEFAULT_REVIEW_DB, connect, write_table
from raceverse.review.weight_adjustment import consecutive_pairs, monthly_weight_coefficients, weight_adjustment

LOGGER = logging.getLogger(__name__)
DEFAULT_FIRST_FIGURE_MONTH = "2016-01-01"
RELIABILITY_UNC_SCALE_S = 0.30
AXES_AND_JSON = {"early_pace_tolerance", "late_acceleration_affinity", "long_spurt_affinity", "deceleration_resistance",
                 "pace_change_affinity", "distance_aptitude_json", "going_aptitude_json"}


@dataclass
class ReviewOutputs:
    race_features: pd.DataFrame
    horse_features: pd.DataFrame
    comparisons: pd.DataFrame
    pre_race_profiles: pd.DataFrame
    sections: pd.DataFrame
    data: ReviewData
    race_ref: pd.DataFrame
    notes: Dict = field(default_factory=dict)
    aptitude_inputs: Optional[pd.DataFrame] = None


def race_time_reliability(frame: pd.DataFrame) -> np.ndarray:
    """比較対象数・馬場差の不確実性・展開の特殊度から 0-1 の信頼度。時計指数が無いレースはNaN。"""
    unc_factor = 1.0 / (1.0 + frame["track_variant_review_unc_s"].to_numpy() / RELIABILITY_UNC_SCALE_S)
    n_factor = np.minimum(1.0, frame["track_variant_review_n"].to_numpy() / 4.0)
    anomaly = np.nan_to_num(frame["pace_anomaly_score"].to_numpy(), nan=1.0)
    pace_factor = 1.0 / (1.0 + 0.25 * np.maximum(0.0, anomaly - 1.5))
    lap_factor = np.where(frame["lap_quality"].to_numpy() == "ok", 1.0, 0.7)
    return unc_factor * n_factor * pace_factor * lap_factor


def build_review(data: ReviewData, first_figure_month: str = DEFAULT_FIRST_FIGURE_MONTH,
                 incident_source: Optional[pd.DataFrame] = None, feature_version: str = FEATURE_VERSION,
                 profile_params: Optional[ProfileParams] = None) -> ReviewOutputs:
    first_month = pd.Timestamp(first_figure_month)
    races, runs = data.races, data.runs
    t0 = time.time()

    sections = standardize_sections(build_section_table(races, data.laps), races)
    lap_features = build_race_lap_features(sections, races)
    congestion = build_race_congestion(data.corner_strings)
    lap_sum = sections.groupby("race_id")["lap_s"].sum().rename("lap_sum_s")
    LOGGER.info("lap features done (%.1fs)", time.time() - t0)

    race_ref = race_reference_table(races, first_month)
    figures = horse_speed_figures(runs, race_ref)
    levels = race_level_features(figures, race_ref)
    groups = build_day_groups(races, race_ref["winner_residual_log"].to_numpy())
    comparisons = build_time_comparisons(races, race_ref, lap_features, groups, feature_version)
    approx_comparisons = build_approx_distance_comparisons(races, race_ref, lap_features, groups, feature_version)
    comparisons = pd.concat([comparisons, approx_comparisons], ignore_index=True) if not approx_comparisons.empty else comparisons
    aggregates = aggregate_upper_class(comparisons)
    approx_aggregates = aggregate_approx_distance(comparisons)
    intraday = intraday_variants(races, race_ref, race_ref["winner_residual_log"].to_numpy())
    LOGGER.info("speed figures + comparisons done (%.1fs)", time.time() - t0)

    positions = horse_positions(runs, data.corner_strings)
    residual = position_vs_gate_residual(runs, races, first_month)
    late = late_speed_features(runs, races, race_ref, first_month)
    source_available = incident_source is not None
    incidents = normalize_incidents(incident_source)
    inc_features = incident_features(runs, incidents, source_available)
    horse = assemble_horse_race_review(runs, figures, positions, residual, late, inc_features, feature_version)
    horse["feature_version"] = feature_version
    horse = horse.merge(runs[["race_id", "horse_id", "horse_name"]], on=["race_id", "horse_id"], how="left")
    weight_frame = horse[["race_id", "horse_id", "weight_carried", "absolute_speed_figure"]].merge(
        runs[["race_id", "horse_id", "date"]], on=["race_id", "horse_id"], how="left").merge(
        race_ref[["race_id", "ref_time_anchor_s"]], on="race_id", how="left")
    weight_coefficients = monthly_weight_coefficients(consecutive_pairs(weight_frame), weight_frame["date"])
    weight_columns = weight_adjustment(weight_frame, weight_coefficients)
    weight_columns[["race_id", "horse_id"]] = weight_frame[["race_id", "horse_id"]].to_numpy()
    horse = horse.merge(weight_columns, on=["race_id", "horse_id"], how="left")
    LOGGER.info("horse review done (%.1fs)", time.time() - t0)

    race = races[["race_id", "date", "win_time_sec", "track", "surface", "distance_m", "class_label", "age_cond", "going",
                  "meet_id", "field_size"]].rename(columns={"win_time_sec": "winner_time_s"})
    race["race_date"] = race["date"].dt.strftime("%Y-%m-%d")
    race = race.drop(columns=["date"])
    race["laps_json"] = race["race_id"].map(sections.groupby("race_id")["lap_s"].apply(lambda s: json.dumps([round(float(v), 1) for v in s])))
    race["section_z_json"] = race["race_id"].map(sections.groupby("race_id")["z"].apply(
        lambda s: json.dumps([None if not np.isfinite(v) else round(float(v), 2) for v in s])))
    race = race.merge(lap_features.drop(columns=["min_n_ref"]), on="race_id", how="left").merge(congestion, on="race_id", how="left")
    ref_cols = race_ref[["race_id", "ref_time_class_s", "ref_time_anchor_s", "variant_review_s", "variant_review_unc_s",
                         "variant_review_n", "variant_pre_s", "variant_pre_unc_s", "variant_pre_n", "sigma_time_s"]].rename(columns={
        "variant_review_s": "track_variant_review_s", "variant_review_unc_s": "track_variant_review_unc_s",
        "variant_review_n": "track_variant_review_n", "variant_pre_s": "track_variant_pre_s",
        "variant_pre_unc_s": "track_variant_pre_unc_s", "variant_pre_n": "track_variant_pre_n"})
    race = race.merge(ref_cols, on="race_id", how="left").merge(levels, on="race_id", how="left").merge(aggregates, on="race_id", how="left")
    race = race.merge(approx_aggregates, on="race_id", how="left").merge(intraday[["race_id", "track_variant_time_s"]], on="race_id", how="left")
    for column in ("upper_class_comparison_count", "direct_comparison_count", "direct_beat_count",
                   "approx_distance_comparison_count", "approx_distance_beat_adjusted_count"):
        race[column] = race[column].fillna(0)
    race["race_time_reliability"] = race_time_reliability(race)
    race["feature_version"] = feature_version
    race["cutoff_version"] = "monthly_walk_forward_v1"
    gap = race["race_id"].map(lap_sum) - race["winner_time_s"]
    race["data_quality"] = np.where(race["ref_time_class_s"].isna(), "no_reference", np.where(
        race["lap_quality"].eq("ok") & (gap.abs() <= 1.0), "ok", "check"))
    race["feature_payload_json"] = [
        json.dumps({"lap_sum_minus_winner_time_s": None if not np.isfinite(g) else round(float(g), 2)}) for g in gap]

    figure_frame = runs[["race_id", "horse_id", "date", "age"]].merge(
        horse[["race_id", "horse_id", "absolute_speed_figure", "position_vs_gate_residual", "late_speed_vs_field_s"]],
        on=["race_id", "horse_id"], how="left")
    profiles = pre_race_profiles(figure_frame, profile_params)
    profiles["model_version"] = f"{feature_version}_profile_v1"
    # 斤量補正済み指数から作った基礎能力(別列。元の base_ability_seconds は変更しない)
    w55_frame = figure_frame.assign(absolute_speed_figure=horse.set_index(["race_id", "horse_id"])["absolute_speed_figure_w55"].reindex(
        pd.MultiIndex.from_frame(figure_frame[["race_id", "horse_id"]])).to_numpy())
    w55_profiles = pre_race_profiles(w55_frame, profile_params)[["race_id", "horse_id", "base_ability_seconds"]].rename(
        columns={"base_ability_seconds": "base_ability_w55_seconds"})
    profiles = profiles.merge(w55_profiles, on=["race_id", "horse_id"], how="left")
    aptitude_frame = runs[["race_id", "horse_id", "date"]].merge(
        horse[["race_id", "horse_id", "absolute_speed_figure"]], on=["race_id", "horse_id"], how="left").merge(
        profiles[["race_id", "horse_id", "base_ability_seconds"]], on=["race_id", "horse_id"], how="left").merge(
        races[["race_id", "distance_m", "surface", "going"]], on="race_id", how="left").merge(
        race[["race_id", "early_pace_z", "late_reacceleration_mps", "long_spurt_m", "late_deceleration_mps", "pace_variability"]],
        on="race_id", how="left")
    aptitude_inputs = prepare_aptitude_inputs(aptitude_frame)
    profiles = profiles.drop(columns=[c for c in profiles.columns if c in AXES_AND_JSON]).merge(
        pre_race_aptitudes(aptitude_inputs), on=["race_id", "horse_id"], how="left")
    LOGGER.info("profiles done (%.1fs)", time.time() - t0)

    last_coefficient = weight_coefficients.dropna(subset=["coef"]).tail(1)
    notes = {"n_comparisons": int(len(comparisons)), "incident_source_available": source_available,
             "weight_coef_per_kg_frac": None if last_coefficient.empty else float(last_coefficient["coef"].iloc[0]),
             "elapsed_seconds": round(time.time() - t0, 1)}
    return ReviewOutputs(race, horse, comparisons, profiles, sections, data, race_ref, notes, aptitude_inputs)


def save_review(outputs: ReviewOutputs, out_db: Path = DEFAULT_REVIEW_DB, feature_version: str = FEATURE_VERSION,
                snapshot_as_of: Optional[pd.Timestamp] = None, first_figure_month: str = DEFAULT_FIRST_FIGURE_MONTH) -> Dict[str, int]:
    connection = connect(out_db)
    try:
        counts = {
            "review_race_features": write_table(connection, "review_race_features", outputs.race_features),
            "review_horse_race_features": write_table(connection, "review_horse_race_features", outputs.horse_features),
            "review_race_time_comparisons": write_table(connection, "review_race_time_comparisons", outputs.comparisons),
            "review_horse_pre_race_profiles": write_table(connection, "review_horse_pre_race_profiles", outputs.pre_race_profiles),
        }
        if snapshot_as_of is not None:
            runs = outputs.data.runs[["race_id", "horse_id", "date", "age"]].merge(
                outputs.horse_features[["race_id", "horse_id", "absolute_speed_figure", "position_vs_gate_residual",
                                        "late_speed_vs_field_s"]], on=["race_id", "horse_id"], how="left")
            snapshots = snapshot_at(runs, snapshot_as_of, f"{feature_version}_profile_v1")
            if outputs.aptitude_inputs is not None:
                axes_columns = [c for c in snapshots.columns if c in AXES_AND_JSON]
                snapshots = snapshots.drop(columns=axes_columns).merge(
                    aptitude_snapshot(outputs.aptitude_inputs, snapshot_as_of), on="horse_id", how="left")
            counts["review_horse_profile_snapshots"] = write_table(connection, "review_horse_profile_snapshots", snapshots)
            counts["review_horse_ability_db"] = write_table(connection, "review_horse_ability_db", build_horse_ability_db(
                outputs.data.runs, outputs.horse_features, outputs.data.races, outputs.aptitude_inputs, snapshot_as_of,
                f"{feature_version}_horse_db_v1")) if outputs.aptitude_inputs is not None else 0
        log = pd.DataFrame([{
            "run_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), "feature_version": feature_version,
            "n_races": len(outputs.race_features), "n_runs": len(outputs.horse_features),
            "first_figure_month": first_figure_month, "elapsed_seconds": outputs.notes.get("elapsed_seconds"),
            "notes_json": json.dumps(outputs.notes, ensure_ascii=False)}])
        write_table(connection, "review_run_log", log)
        return counts
    finally:
        connection.close()


def run_build(db_path: Path = DEFAULT_DB, min_year: int = 2015, out_db: Path = DEFAULT_REVIEW_DB,
              first_figure_month: str = DEFAULT_FIRST_FIGURE_MONTH, snapshot_as_of: Optional[str] = None) -> Dict[str, int]:
    data = load_review_data(db_path, min_year)
    outputs = build_review(data, first_figure_month)
    as_of = pd.Timestamp(snapshot_as_of) if snapshot_as_of else data.races["date"].max() + pd.Timedelta(days=1)
    return save_review(outputs, out_db, snapshot_as_of=as_of, first_figure_month=first_figure_month)
