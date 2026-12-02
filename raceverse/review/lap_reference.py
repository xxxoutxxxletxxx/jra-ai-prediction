"""区間ラップの構造と基準ラップ(仕様3.1)。

JRAのラップは先頭馬の区間タイムで、全馬の個別ラップではない。区間長が一様でない(端数が先頭区間)ため、
全て速度(m/s)へ換算して比較する。基準は「対象月より前」のコース別実績を (surface, distance) へ階層縮小して作る。
  z_i = (v_i - mu_i) / max(sigma_i, sigma_floor)   v_i = 区間距離/区間タイム   z>0 はその区間が基準より速い
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from raceverse.review.stats import month_start, past_only_moments, shrink

SIGMA_FLOOR_MPS = 0.10
SHRINK_K = 20.0
MIN_LAP_SECONDS = 5.0
MAX_LAP_SECONDS = 25.0


def course_key(races: pd.DataFrame) -> pd.Series:
    """同じ競馬場・芝ダ・距離・内外回り(TrackCD)。同条件(A0-A2)の識別に使う。"""
    return (races["track"].astype(str) + "|" + races["surface"].astype(str) + "|"
            + races["distance_m"].astype(str) + "|" + races["track_cd"].astype(str))


def section_lengths(distance_m: int) -> np.ndarray:
    """先頭区間が端数(100m等)で、以降は200m。"""
    distance_m = int(distance_m)
    first = distance_m % 200 or 200
    count = int(np.ceil(distance_m / 200.0))
    return np.array([first] + [200] * (count - 1), dtype=float)


def build_section_table(races: pd.DataFrame, laps: np.ndarray) -> pd.DataFrame:
    """race_id, section(0..), start_m, end_m, length_m, lap_s, speed_mps を long 形式で返す。ラップ欠損・異常のレースは除外。"""
    columns = {name: [] for name in ("race_id", "section", "start_m", "end_m", "length_m", "lap_s")}
    for index, (race_id, distance) in enumerate(zip(races["race_id"].to_numpy(), races["distance_m"].to_numpy())):
        lengths = section_lengths(distance)
        n = len(lengths)
        if n > laps.shape[1]:
            continue
        lap = laps[index, :n].astype(float)
        if not np.all((lap >= MIN_LAP_SECONDS) & (lap <= MAX_LAP_SECONDS)) or laps[index, n:].sum() > 0:
            continue
        ends = np.cumsum(lengths)
        columns["race_id"].append(np.full(n, race_id, dtype=object))
        columns["section"].append(np.arange(n))
        columns["start_m"].append(ends - lengths)
        columns["end_m"].append(ends)
        columns["length_m"].append(lengths)
        columns["lap_s"].append(lap)
    if not columns["race_id"]:
        return pd.DataFrame(columns=["race_id", "section", "start_m", "end_m", "length_m", "lap_s", "speed_mps"])
    table = pd.DataFrame({name: np.concatenate(parts) for name, parts in columns.items()})
    table["speed_mps"] = table["length_m"] / table["lap_s"]
    return table


def standardize_sections(sections: pd.DataFrame, races: pd.DataFrame, sigma_floor: float = SIGMA_FLOOR_MPS,
                         k: float = SHRINK_K) -> pd.DataFrame:
    """各区間に mu / sigma / z / n_ref を付ける。基準は対象月より前の同コース実績(縮小先は surface×distance)。"""
    meta = races.set_index("race_id")
    frame = sections.copy()
    frame["course_key"] = frame["race_id"].map(course_key(races).set_axis(races["race_id"]))
    frame["surface_distance"] = frame["race_id"].map(
        (races["surface"].astype(str) + "|" + races["distance_m"].astype(str)).set_axis(races["race_id"]))
    frame["month"] = month_start(frame["race_id"].map(meta["date"]))
    child = past_only_moments(frame, ["course_key", "section"], frame["month"], "speed_mps")
    parent = past_only_moments(frame, ["surface_distance", "section"], frame["month"], "speed_mps")
    frame["mu_mps"] = shrink(child["mean"].to_numpy(), child["n"].to_numpy(), parent["mean"].to_numpy(), k)
    var = shrink(child["var"].to_numpy(), np.maximum(child["n"].to_numpy() - 1, 0), parent["var"].to_numpy(), k)
    frame["sigma_mps"] = np.maximum(np.sqrt(np.where(np.isfinite(var), var, np.nan)), sigma_floor)
    frame["n_ref"] = child["n"].to_numpy()
    frame["z"] = (frame["speed_mps"] - frame["mu_mps"]) / frame["sigma_mps"]
    return frame.drop(columns=["surface_distance"])
