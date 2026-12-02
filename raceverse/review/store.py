"""回顧テーブルの保存先。既存 data/raw/race.db は一切変更せず、別ファイルの新規テーブルへ書く(仕様2・7)。

SQLite の複合PKで再実行は INSERT OR REPLACE(同入力→同結果)。列に無い値は NULL。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from raceverse.config import ROOT

DEFAULT_REVIEW_DB = ROOT / "data" / "cache" / "review" / "review_base.db"

TABLES: Dict[str, Dict] = {
    "review_race_features": {
        "pk": ["race_id", "feature_version"],
        "columns": [
            "race_id TEXT", "feature_version TEXT", "race_date TEXT", "cutoff_version TEXT",
            "track TEXT", "surface TEXT", "distance_m INTEGER", "class_label TEXT", "age_cond TEXT", "going INTEGER",
            "meet_id TEXT", "field_size INTEGER", "laps_json TEXT", "section_z_json TEXT",
            "early_pace_z REAL", "middle_pace_z REAL", "late_pace_z REAL", "mid_relaxation_mps REAL",
            "late_reacceleration_mps REAL", "late_deceleration_mps REAL", "long_spurt_m REAL", "pace_variability REAL",
            "pace_anomaly_score REAL", "front_pack_congestion REAL", "front_pack_gap_n REAL", "front_pack_corner REAL",
            "lap_quality TEXT", "data_quality TEXT", "feature_payload_json TEXT",
            "ref_time_class_s REAL", "ref_time_anchor_s REAL", "winner_time_s REAL",
            "track_variant_review_s REAL", "track_variant_review_unc_s REAL", "track_variant_review_n REAL",
            "track_variant_pre_s REAL", "track_variant_pre_unc_s REAL", "track_variant_pre_n REAL", "sigma_time_s REAL",
            "race_winner_absolute_speed REAL", "race_top3_absolute_speed_mean REAL", "race_top5_absolute_speed_median REAL",
            "race_field_absolute_speed_mean REAL", "race_field_absolute_speed_std REAL", "race_field_absolute_speed_iqr REAL",
            "race_level_vs_class REAL", "race_top3_vs_class_z REAL", "race_level_above_class_probability REAL",
            "race_time_reliability REAL",
            "upper_class_comparison_count REAL", "beat_higher_class_time_count REAL", "beat_higher_class_time_rate REAL",
            "best_upper_class_gap_s REAL", "median_upper_class_gap_s REAL",
            "best_upper_class_adjusted_gap_s REAL", "median_upper_class_adjusted_gap_s REAL",
            "beat_higher_class_time_adjusted_count REAL", "direct_comparison_count REAL", "direct_beat_count REAL",
            "direct_best_adjusted_gap_s REAL",
            "track_variant_time_s REAL", "approx_distance_comparison_count REAL", "approx_distance_beat_adjusted_count REAL",
            "approx_distance_best_adjusted_gap_s REAL", "approx_distance_median_adjusted_gap_s REAL",
        ],
    },
    "review_horse_race_features": {
        "pk": ["race_id", "horse_id", "feature_version"],
        "columns": [
            "race_id TEXT", "horse_id TEXT", "feature_version TEXT", "horse_name TEXT", "umaban INTEGER", "finish INTEGER",
            "first_corner_relative_position REAL", "last_corner_relative_position REAL", "position_gain REAL",
            "position_variability REAL", "front_quartile_corner_share REAL", "position_vs_gate_residual REAL",
            "corner_gap_min_lengths REAL", "corner_gap_max_lengths REAL", "last_corner_gap_ahead_level REAL",
            "position_data_quality TEXT",
            "raw_time_seconds REAL", "adjusted_time_seconds REAL", "performance_seconds REAL",
            "raw_speed_advantage_s REAL", "normalized_speed_advantage_s REAL",
            "absolute_speed_figure REAL", "absolute_speed_figure_pre REAL", "relative_to_class_figure REAL", "speed_z REAL",
            "speed_figure_uncertainty REAL",
            "last3f_sec REAL", "late_speed_seconds REAL", "late_speed_vs_field_s REAL",
            "incident_count REAL", "incident_types_json TEXT", "incident_adjusted INTEGER",
            "estimated_external_loss_seconds REAL", "estimated_external_advantage_seconds REAL", "loss_std_seconds REAL",
            "review_adjusted_performance REAL", "performance_uncertainty REAL", "provenance_json TEXT",
            "weight_carried_kg REAL", "weight_adjustment_s REAL", "absolute_speed_figure_w55 REAL",
        ],
    },
    "review_race_time_comparisons": {
        "pk": ["target_race_id", "comparison_race_id", "feature_version"],
        "columns": [
            "target_race_id TEXT", "comparison_race_id TEXT", "feature_version TEXT", "comparison_scope TEXT",
            "condition_match_level TEXT", "target_class TEXT", "comparison_class TEXT", "days_apart INTEGER",
            "target_winner_time_s REAL", "comparison_winner_time_s REAL", "raw_gap_s REAL", "adjusted_gap_s REAL",
            "variant_target_s REAL", "variant_comparison_s REAL", "variant_uncertainty_s REAL",
            "beat_higher_class_time INTEGER", "beat_higher_class_time_adjusted INTEGER", "comparison_quality REAL",
            "provenance_json TEXT",
        ],
    },
    "review_incidents": {
        "pk": ["race_id", "horse_id", "incident_id"],
        "columns": [
            "race_id TEXT", "horse_id TEXT", "incident_id INTEGER", "incident_type TEXT", "phase TEXT", "source_text TEXT",
            "source_id TEXT", "severity_raw TEXT", "observed_or_inferred TEXT", "incident_probability REAL",
            "estimated_loss_seconds REAL", "loss_std_seconds REAL", "parser_version TEXT",
        ],
    },
    "review_horse_profile_snapshots": {
        "pk": ["horse_id", "as_of_date", "model_version"],
        "columns": [
            "horse_id TEXT", "as_of_date TEXT", "model_version TEXT", "base_ability_seconds REAL",
            "base_uncertainty_seconds REAL", "early_position_ability REAL", "cruising_ability REAL", "late_speed_ability REAL",
            "early_pace_tolerance REAL", "late_acceleration_affinity REAL", "long_spurt_affinity REAL",
            "deceleration_resistance REAL", "pace_change_affinity REAL", "distance_aptitude_json TEXT",
            "going_aptitude_json TEXT", "effective_race_count REAL", "profile_confidence REAL", "supporting_race_ids_json TEXT",
        ],
    },
    "review_horse_pre_race_profiles": {
        "pk": ["race_id", "horse_id", "model_version"],
        "columns": [
            "race_id TEXT", "horse_id TEXT", "model_version TEXT", "base_ability_seconds REAL",
            "base_uncertainty_seconds REAL", "observed_skill_seconds REAL", "early_position_ability REAL",
            "late_speed_ability REAL", "effective_race_count REAL", "prior_races REAL", "supporting_race_ids_json TEXT",
            "early_pace_tolerance REAL", "late_acceleration_affinity REAL", "long_spurt_affinity REAL",
            "deceleration_resistance REAL", "pace_change_affinity REAL", "distance_aptitude_json TEXT", "going_aptitude_json TEXT",
            "base_ability_w55_seconds REAL",
        ],
    },
    "review_horse_ability_db": {
        "pk": ["horse_id", "as_of_date", "model_version"],
        "columns": [
            "horse_id TEXT", "as_of_date TEXT", "model_version TEXT", "horse_name TEXT", "sex TEXT", "latest_age INTEGER",
            "n_runs INTEGER", "n_runs_365d INTEGER", "is_active INTEGER", "first_race_date TEXT", "last_race_date TEXT", "last_race_id TEXT",
            "base_ability_seconds REAL", "base_ability_w55_seconds REAL", "base_uncertainty_seconds REAL", "effective_race_count REAL",
            "profile_confidence REAL", "ability_percentile REAL", "best_figure_w55 REAL", "last_figure_w55 REAL", "mean3_figure_w55 REAL",
            "recent_form_delta REAL", "early_position_ability REAL", "late_speed_ability REAL",
            "early_pace_tolerance REAL", "late_acceleration_affinity REAL", "long_spurt_affinity REAL",
            "deceleration_resistance REAL", "pace_change_affinity REAL", "distance_aptitude_json TEXT", "going_aptitude_json TEXT",
            "best_distance_band TEXT", "best_going_group TEXT", "recent_runs_json TEXT", "supporting_race_ids_json TEXT",
        ],
    },
    "review_run_log": {
        "pk": ["run_at", "feature_version"],
        "columns": ["run_at TEXT", "feature_version TEXT", "n_races INTEGER", "n_runs INTEGER", "first_figure_month TEXT",
                    "elapsed_seconds REAL", "notes_json TEXT"],
    },
}


def _column_names(table: str) -> List[str]:
    return [column.split()[0] for column in TABLES[table]["columns"]]


def connect(path: Path = DEFAULT_REVIEW_DB) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path))
    for table, spec in TABLES.items():
        connection.execute(
            f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(spec['columns'])}, PRIMARY KEY ({', '.join(spec['pk'])}))")
        existing = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
        for column in spec["columns"]:
            if column.split()[0] not in existing:  # 旧版で作ったDBへ列を足す(既存の行はNULL)
                connection.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
    connection.commit()
    return connection


def write_table(connection: sqlite3.Connection, table: str, frame: pd.DataFrame) -> int:
    columns = _column_names(table)
    data = frame.reindex(columns=columns)
    data = data.astype(object).where(data.notna(), None)
    for column in data.columns:
        if isinstance(data[column].dtype, pd.DatetimeTZDtype) or str(data[column].dtype).startswith("datetime"):
            data[column] = data[column].astype(str)
    placeholders = ", ".join("?" for _ in columns)
    rows = [tuple(_py(v) for v in row) for row in data.itertuples(index=False, name=None)]
    connection.executemany(f"INSERT OR REPLACE INTO {table} ({', '.join(columns)}) VALUES ({placeholders})", rows)
    connection.commit()
    return len(rows)


def _py(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return int(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    return value
