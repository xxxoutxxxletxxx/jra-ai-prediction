"""v3 特徴の入力表(馬×走)を回顧テーブルと生DBから作る。"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from raceverse.adapters.race_data import COURSE_FEATURES_CSV, RACE_KEY, make_race_id
from raceverse.config import DEFAULT_DB
from raceverse.review.store import DEFAULT_REVIEW_DB

FIG_CLIP = (-8.0, 6.0)  # features.FIG_CLIP と同じ(外れ値が1走で能力を壊さない)


def load_review_tables(db_path: Path = DEFAULT_REVIEW_DB, feature_version: str = "review_v1") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        horse = pd.read_sql_query(
            "SELECT race_id, horse_id, umaban, finish, first_corner_relative_position, position_vs_gate_residual, "
            "absolute_speed_figure, late_speed_vs_field_s FROM review_horse_race_features WHERE feature_version=?",
            connection, params=(feature_version,))
        race = pd.read_sql_query(
            "SELECT race_id, race_date, track, surface, distance_m, going, field_size, class_label, laps_json, section_z_json, "
            "lap_quality FROM review_race_features WHERE feature_version=?", connection, params=(feature_version,))
        profile = pd.read_sql_query(
            "SELECT race_id, horse_id, base_ability_seconds, observed_skill_seconds, effective_race_count, early_position_ability "
            "FROM review_horse_pre_race_profiles", connection)
    finally:
        connection.close()
    return horse, race, profile


def load_track_cd(db_path: Path = DEFAULT_DB, min_year: int = 2015) -> pd.DataFrame:
    """race_id -> TrackCD(内外回りを含む)。回顧テーブルには無いため生DBから読む。"""
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        ra = pd.read_sql_query(
            f"SELECT {', '.join(RACE_KEY)}, headMakeDate, TrackCD FROM NL_RA_RACE WHERE idYear >= '{int(min_year)}' "
            "AND idJyoCD BETWEEN '01' AND '10'", connection)
    finally:
        connection.close()
    ra["race_id"] = make_race_id(ra)
    ra = ra.sort_values("headMakeDate").drop_duplicates("race_id", keep="last")
    ra["track_cd"] = ra["TrackCD"].astype(str).str.strip()
    return ra[["race_id", "track_cd"]]


def load_first_corner() -> pd.DataFrame:
    """コース別の最初のコーナーまでの距離(m)。無い/コーナーなしは NaN。"""
    if not COURSE_FEATURES_CSV.exists():
        return pd.DataFrame(columns=["track", "distance_m", "track_cd", "first_turn_m"])
    frame = pd.read_csv(COURSE_FEATURES_CSV, encoding="utf-8-sig", dtype={"TrackCD": str})
    out = pd.DataFrame({
        "track": frame["JyoCD"].astype(int).astype(str).str.zfill(2),
        "distance_m": frame["Kyori_m"].astype(int),
        "track_cd": frame["TrackCD"].astype(str),
        "first_turn_m": pd.to_numeric(frame["first_corner_distance_m"], errors="coerce").where(frame["no_corner_course"] == 0),
    })
    return out.drop_duplicates(["track", "distance_m", "track_cd"])


def build_runs(horse: pd.DataFrame, race: pd.DataFrame, profile: pd.DataFrame, track_cd: pd.DataFrame) -> pd.DataFrame:
    """馬×走の表。y は「その走の直前時点の基礎能力に対する期待超過」(正=良い)。回顧v2の適性と同じ定義。"""
    race = race.copy()
    race["date"] = pd.to_datetime(race["race_date"])
    race = race.merge(track_cd, on="race_id", how="left").merge(load_first_corner(), on=["track", "distance_m", "track_cd"], how="left")
    runs = horse.merge(race.drop(columns=["race_date"]), on="race_id", how="left").merge(profile, on=["race_id", "horse_id"], how="left")
    runs["going"] = pd.to_numeric(runs["going"], errors="coerce")
    runs["fig"] = pd.to_numeric(runs["absolute_speed_figure"], errors="coerce").clip(*FIG_CLIP)
    runs["y"] = runs["fig"] - pd.to_numeric(runs["base_ability_seconds"], errors="coerce")
    runs["umaban"] = pd.to_numeric(runs["umaban"], errors="coerce")
    runs["field_size"] = pd.to_numeric(runs["field_size"], errors="coerce")
    runs["surf_idx"] = runs["surface"].map({"turf": 0, "dirt": 1}).fillna(-1).astype(int)
    return runs.sort_values(["horse_id", "date", "race_id"], kind="stable").reset_index(drop=True)


def distance_band_name(distance_m: pd.Series) -> pd.Series:
    d = pd.to_numeric(distance_m, errors="coerce")
    return pd.cut(d, [0, 1300, 1700, 2100, 10_000], labels=["sprint", "mile", "middle", "long"]).astype(object)


def decay_matrix(day: np.ndarray, half_life: float) -> np.ndarray:
    """W[t, i] = 0.5^((day_t - day_i)/half_life)(day_i < day_t のみ。同日・未来は0)。"""
    gap = day[:, None] - day[None, :]
    return np.where(gap > 0, 0.5 ** (np.maximum(gap, 0) / half_life), 0.0)


def day_numbers(dates: pd.Series) -> np.ndarray:
    return pd.to_datetime(dates).to_numpy().astype("datetime64[D]").astype(np.int64).astype(float)
