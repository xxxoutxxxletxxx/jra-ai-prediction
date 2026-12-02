"""適性5軸・距離適性・馬場適性(仕様5.3の未実装項目)。事前情報(対象日より前の走)だけで作る。

基礎能力(profile_model の base_ability_seconds)を超えた/下回った分を「期待超過」とみなし、
その馬が「どんなレース形状・距離・馬場で期待を超えやすいか」を縮小推定する。

  y_i   = clip(absolute_speed_figure_i) - base_ability_i(その走の直前時点の事前値)    期待超過(秒, 正 = 良い)
  x_i^a = 軸 a のレース特徴を、対象月より前の全レースの平均・標準偏差で標準化した値(±4でclip)
  beta_a(月) = 対象月より前の全馬の y を x へ回帰した原点通り傾き(レース形状が全馬に与える平均的な影響)
  u_i^a = y_i - beta_a * x_i^a                                                       その馬だけの上下ぶれ
  軸の適性 = Σ w x u / (Σ w x^2 + K)        w = 0.5^(日数/半減期), 対象日より前の走のみ。K と半減期は軸ごと(AXIS_PARAMS)。0 = 平均的、正 = x が大きいレースで強い

軸と特徴(符号はレース特徴の向きのまま。正 = そのレース形状で期待を超える):
  early_pace_tolerance       = early_pace_z              先頭の序盤が速い(基準比)レースで強い
  late_acceleration_affinity = late_reacceleration_mps   中盤から終盤へ再加速するレースで強い
  long_spurt_affinity        = long_spurt_m              長く脚を使う(終盤の持続)レースで強い
  deceleration_resistance    = late_deceleration_mps     終盤に失速するレースでも崩れない(= 消耗戦に強い)
  pace_change_affinity       = pace_variability          ラップの緩急が大きいレースで強い

距離適性・馬場適性は軸ではなく区分別の期待超過の縮小平均: Σ w y / (Σ w + K)(K=10, 半減期365日)。
  距離: sprint(≤1300) / mile(~1700) / middle(~2100) / long(2101~)   馬場: {turf,dirt}×{firm(良), wet(稍重以上)}
履歴の無い軸・区分は 0(=事前平均)のまま。JSON には履歴のある区分だけを n(重み付き件数)とともに出す。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

from raceverse.review.stats import month_start, past_only_moments

AXIS_SOURCES: Dict[str, str] = {
    "early_pace_tolerance": "early_pace_z",
    "late_acceleration_affinity": "late_reacceleration_mps",
    "long_spurt_affinity": "long_spurt_m",
    "deceleration_resistance": "late_deceleration_mps",
    "pace_change_affinity": "pace_variability",
}
AXES = tuple(AXIS_SOURCES)
DISTANCE_BANDS = ("sprint", "mile", "middle", "long")
GOING_GROUPS = ("turf_firm", "turf_wet", "dirt_firm", "dirt_wet")
PERF_CLIP = (-8.0, 6.0)
X_CLIP = 4.0
MIN_STANDARDIZE_RACES = 500
MIN_SLOPE_RUNS = 20_000
MIN_GROUP_WEIGHT = 0.01  # 古い走だけで重みがほぼ0の区分はJSONに出さない


# 軸ごとの (K, 半減期日数)。選択期間 2019-2021 の「期待超過の二乗誤差の改善率」が最大の組をグリッド
# K∈{3,10,30,100,300} × 半減期∈{180,730} から選び、2022年以降で再確認した(docs/review_model_validation.md)。
AXIS_PARAMS: Dict[str, tuple] = {
    "early_pace_tolerance": (30.0, 730.0),
    "late_acceleration_affinity": (100.0, 730.0),
    "long_spurt_affinity": (100.0, 180.0),
    "deceleration_resistance": (100.0, 730.0),
    "pace_change_affinity": (300.0, 730.0),
}


@dataclass
class AptitudeParams:
    axis_params: Dict[str, tuple] = field(default_factory=lambda: dict(AXIS_PARAMS))
    k_distance: float = 10.0  # K∈{3,10,30,100}×半減期{365,1000}を2019-2021で選択(K=3は過学習で2022年以降も負)
    k_going: float = 10.0
    half_life_band_days: float = 365.0


REQUIRED_COLUMNS = ["race_id", "horse_id", "date", "absolute_speed_figure", "base_ability_seconds", "distance_m", "surface", "going"] \
    + list(AXIS_SOURCES.values())


def distance_band(distance_m: pd.Series) -> np.ndarray:
    d = pd.to_numeric(distance_m, errors="coerce").to_numpy(dtype=float)
    return np.select([d <= 1300, d <= 1700, d <= 2100, d > 2100], [0, 1, 2, 3], default=-1)


def going_group(surface: pd.Series, going: pd.Series) -> np.ndarray:
    turf = (surface.astype(str).to_numpy() == "turf")
    code = pd.to_numeric(going, errors="coerce").to_numpy(dtype=float)
    wet = code >= 2
    valid = (code >= 1) & (code <= 4)
    index = np.where(turf, np.where(wet, 1, 0), np.where(wet, 3, 2))
    return np.where(valid, index, -1)


def past_only_slope(month: pd.Series, x: np.ndarray, y: np.ndarray, min_runs: Optional[int] = None) -> np.ndarray:
    """各行について「その行の月の月初より前」の全行から求めた原点通りの傾き Σxy/Σxx。標本が min_runs 未満はNaN。"""
    min_runs = MIN_SLOPE_RUNS if min_runs is None else min_runs
    valid = np.isfinite(x) & np.isfinite(y)
    frame = pd.DataFrame({"m": month_start(month).to_numpy(), "n": valid.astype(float),
                          "xy": np.where(valid, x * y, 0.0), "xx": np.where(valid, x * x, 0.0)})
    monthly = frame.groupby("m").sum().sort_index()
    cumulative = monthly.cumsum() - monthly
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where((cumulative["n"] >= min_runs) & (cumulative["xx"] > 0), cumulative["xy"] / cumulative["xx"], np.nan)
    return frame["m"].map(pd.Series(slope, index=monthly.index)).to_numpy(dtype=float)


def prepare_aptitude_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """走ごとの入力。frame は REQUIRED_COLUMNS を持つ(レース特徴はそのレースの事後の値。使うのは「過去走の x」だけ)。"""
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise KeyError(f"aptitude inputs missing columns: {missing}")
    work = frame[REQUIRED_COLUMNS].copy()
    races = work.drop_duplicates("race_id")[["race_id", "date"] + list(AXIS_SOURCES.values())].reset_index(drop=True)
    races["_all"] = "all"
    for axis, column in AXIS_SOURCES.items():
        moments = past_only_moments(races, ["_all"], races["date"], column)
        sd = np.sqrt(moments["var"].to_numpy())
        ok = (moments["n"].to_numpy() >= MIN_STANDARDIZE_RACES) & (sd > 0)
        z = np.where(ok, (pd.to_numeric(races[column], errors="coerce").to_numpy(dtype=float) - moments["mean"].to_numpy()) / np.where(ok, sd, 1.0), np.nan)
        races[f"x_{axis}"] = np.clip(z, -X_CLIP, X_CLIP)
    work = work.merge(races[["race_id"] + [f"x_{a}" for a in AXES]], on="race_id", how="left")
    y = np.clip(pd.to_numeric(work["absolute_speed_figure"], errors="coerce").to_numpy(dtype=float), *PERF_CLIP) \
        - pd.to_numeric(work["base_ability_seconds"], errors="coerce").to_numpy(dtype=float)
    work["y"] = y
    for axis in AXES:
        x = work[f"x_{axis}"].to_numpy(dtype=float)
        beta = past_only_slope(work["date"], x, y)
        work[f"u_{axis}"] = y - beta * x
        work[f"beta_{axis}"] = beta
    work["distance_band"] = distance_band(work["distance_m"])
    work["going_group"] = going_group(work["surface"], work["going"])
    return work


def _group_values(weights: np.ndarray, y: np.ndarray, labels: np.ndarray, names, k: float) -> list:
    out = [dict() for _ in range(weights.shape[0])]
    for index, name in enumerate(names):
        indicator = ((labels == index) & np.isfinite(y)).astype(float)
        den = weights @ indicator
        num = weights @ np.where(indicator > 0, y, 0.0)
        value = num / (den + k)
        for row in np.flatnonzero(den >= MIN_GROUP_WEIGHT):
            out[row][name] = {"aptitude": round(float(value[row]), 3) + 0.0, "n": round(float(den[row]), 2)}
    return out


def _aptitudes(day: np.ndarray, x: np.ndarray, u: np.ndarray, y: np.ndarray, band: np.ndarray, going: np.ndarray, targets: np.ndarray,
               params: "AptitudeParams", include_groups: bool = True):
    gap = targets[:, None] - day[None, :]
    mask = gap > 0
    w_band = np.where(mask, 0.5 ** (gap / params.half_life_band_days), 0.0)
    valid = np.isfinite(x) & np.isfinite(u)
    axes = np.zeros((len(targets), len(AXES)))
    for k, axis in enumerate(AXES):
        k_axis, half_life = params.axis_params[axis]
        weights = np.where(mask, 0.5 ** (gap / half_life), 0.0)
        num = weights @ np.where(valid[:, k], x[:, k] * u[:, k], 0.0)
        den = weights @ np.where(valid[:, k], x[:, k] ** 2, 0.0)
        axes[:, k] = num / (den + k_axis)
    if not include_groups:
        empty = [dict() for _ in range(len(targets))]
        return axes, empty, empty
    distance = _group_values(w_band, y, band, DISTANCE_BANDS, params.k_distance)
    ground = _group_values(w_band, y, going, GOING_GROUPS, params.k_going)
    return axes, distance, ground


def _horse_arrays(sub: pd.DataFrame):
    day = sub["date"].to_numpy().astype("datetime64[D]").astype(np.int64).astype(float)
    x = sub[[f"x_{a}" for a in AXES]].to_numpy(dtype=float)
    u = sub[[f"u_{a}" for a in AXES]].to_numpy(dtype=float)
    return day, x, u, sub["y"].to_numpy(dtype=float), sub["distance_band"].to_numpy(), sub["going_group"].to_numpy()


def pre_race_aptitudes(inputs: pd.DataFrame, params: Optional["AptitudeParams"] = None, include_groups: bool = True) -> pd.DataFrame:
    """各走の直前時点の適性。その走より前(日付が厳密に前)の走だけを使う。同日の別走は使わない。"""
    params = params or AptitudeParams()
    inputs = inputs.reset_index(drop=True)
    n = len(inputs)
    axes_out = np.zeros((n, len(AXES)))
    distance_out = [None] * n
    going_out = [None] * n
    for _, index in inputs.groupby("horse_id", sort=False).indices.items():
        sub = inputs.iloc[index].sort_values("date", kind="stable")
        order = sub.index.to_numpy()
        day, x, u, y, band, going = _horse_arrays(sub)
        axes, distance, ground = _aptitudes(day, x, u, y, band, going, day, params, include_groups)
        axes_out[order] = axes
        for k, row in enumerate(order):
            distance_out[row] = json.dumps(distance[k], ensure_ascii=False) if distance[k] else None
            going_out[row] = json.dumps(ground[k], ensure_ascii=False) if ground[k] else None
    result = inputs[["race_id", "horse_id"]].copy()
    for k, axis in enumerate(AXES):
        result[axis] = axes_out[:, k]
    result["distance_aptitude_json"] = distance_out
    result["going_aptitude_json"] = going_out
    return result


def aptitude_snapshot(inputs: pd.DataFrame, as_of: pd.Timestamp, params: Optional["AptitudeParams"] = None) -> pd.DataFrame:
    """as_of より前の走だけで馬別の適性を作る。"""
    params = params or AptitudeParams()
    as_of_day = float(np.datetime64(as_of, "D").astype(np.int64))
    history = inputs[inputs["date"] < as_of]
    rows = []
    for horse_id, sub in history.groupby("horse_id", sort=False):
        day, x, u, y, band, going = _horse_arrays(sub.sort_values("date", kind="stable"))
        axes, distance, ground = _aptitudes(day, x, u, y, band, going, np.array([as_of_day]), params)
        row = {"horse_id": horse_id}
        row.update({axis: float(axes[0, k]) for k, axis in enumerate(AXES)})
        row["distance_aptitude_json"] = json.dumps(distance[0], ensure_ascii=False) if distance[0] else None
        row["going_aptitude_json"] = json.dumps(ground[0], ensure_ascii=False) if ground[0] else None
        rows.append(row)
    return pd.DataFrame(rows, columns=["horse_id"] + list(AXES) + ["distance_aptitude_json", "going_aptitude_json"])
