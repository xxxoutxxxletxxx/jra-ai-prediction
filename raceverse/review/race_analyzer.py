"""レースのラップ形状(仕様3.2)。全指標は section z(基準ラップからの標準化)と速度(m/s)から連続値で出す。

名称ラベル(瞬発型など)は連続値からの表示用であり、目的変数にしない。
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

EARLY_M = 600.0
LATE_M = 600.0
LONG_SPURT_Z = 0.0
MIN_REF_N = 30


def _wmean(values: np.ndarray, weights: np.ndarray) -> float:
    ok = np.isfinite(values)
    if not ok.any():
        return float("nan")
    return float(np.sum(values[ok] * weights[ok]) / np.sum(weights[ok]))


def analyze_race_laps(group: pd.DataFrame, distance_m: float, z_threshold: float = LONG_SPURT_Z) -> Dict[str, float]:
    """1レース分の区間表(section昇順)から特徴量dictを返す。中盤区間が無ければ該当値はNaN。"""
    group = group.sort_values("section")
    mid_pt = ((group["start_m"] + group["end_m"]) / 2.0).to_numpy()
    length = group["length_m"].to_numpy()
    speed = group["speed_mps"].to_numpy()
    z = group["z"].to_numpy()
    early = mid_pt < EARLY_M
    late = mid_pt > distance_m - LATE_M
    middle = ~early & ~late

    def mean_speed(mask: np.ndarray) -> float:
        return _wmean(speed[mask], length[mask]) if mask.any() else float("nan")

    out = {
        "early_pace_z": _wmean(z[early], length[early]) if early.any() else float("nan"),
        "middle_pace_z": _wmean(z[middle], length[middle]) if middle.any() else float("nan"),
        "late_pace_z": _wmean(z[late], length[late]) if late.any() else float("nan"),
    }
    v_early, v_mid, v_late = mean_speed(early), mean_speed(middle), mean_speed(late)
    out["mid_relaxation_mps"] = v_early - v_mid if middle.any() else float("nan")
    out["late_reacceleration_mps"] = v_late - v_mid if middle.any() else float("nan")
    late_idx = np.flatnonzero(late)
    if len(late_idx) >= 2:
        half = len(late_idx) // 2
        out["late_deceleration_mps"] = _wmean(speed[late_idx[:half]], length[late_idx[:half]]) - _wmean(
            speed[late_idx[-half:]], length[late_idx[-half:]])
    else:
        out["late_deceleration_mps"] = float("nan")
    spurt = 0.0
    for value, section_len in zip(z[::-1], length[::-1]):
        if np.isfinite(value) and value > z_threshold:
            spurt += section_len
        else:
            break
    out["long_spurt_m"] = spurt if np.isfinite(z).any() else float("nan")
    finite = z[np.isfinite(z)]
    out["pace_variability"] = float(np.std(finite)) if len(finite) >= 3 else float("nan")
    out["pace_cv"] = float(np.std(speed) / np.mean(speed)) if len(speed) >= 3 else float("nan")
    # 対角共分散(各区間のzが既に標準化済み)のMahalanobis距離 = zのRMS。区間間相関は考慮しない初期版。
    out["pace_anomaly_score"] = float(np.sqrt(np.mean(finite ** 2))) if len(finite) >= 3 else float("nan")
    out["first_3f_like_s"] = float(group["lap_s"].to_numpy()[early].sum()) if early.any() else float("nan")
    out["last_3f_like_s"] = float(group["lap_s"].to_numpy()[late].sum()) if late.any() else float("nan")
    out["min_n_ref"] = float(group["n_ref"].min())
    return out


def build_race_lap_features(sections_z: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    distance = races.set_index("race_id")["distance_m"]
    rows = []
    for race_id, group in sections_z.groupby("race_id", sort=False):
        features = analyze_race_laps(group, float(distance[race_id]))
        features["race_id"] = race_id
        rows.append(features)
    frame = pd.DataFrame(rows)
    frame["lap_quality"] = np.where(frame["min_n_ref"] >= MIN_REF_N, "ok", "reference_sparse")
    return frame
