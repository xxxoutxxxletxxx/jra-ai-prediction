"""未来情報を遮断する集計ユーティリティ。

past_only_moments: 各行について「同じキーで、その行が属する月の月初より前」の行だけから n / mean / var を返す。
(当月の行は自分自身を含めて一切使わない。既存 raceverse/baselines.py の月次walk-forwardと同じ粒度)
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd


def month_start(dates: pd.Series) -> pd.Series:
    return pd.to_datetime(dates).dt.to_period("M").dt.start_time


def past_only_moments(frame: pd.DataFrame, keys: Sequence[str], month: pd.Series, value: str) -> pd.DataFrame:
    keys = list(keys)
    work = frame[keys].copy()
    work["_m"] = month_start(month).to_numpy()  # 日付が渡されても月初へ丸める(同月内の行は互いに使わない)
    raw = pd.to_numeric(frame[value], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(raw)
    work["_n"] = valid.astype(float)
    work["_v"] = np.where(valid, raw, 0.0)
    work["_v2"] = work["_v"] ** 2
    agg = work.groupby(keys + ["_m"], sort=True)[["_n", "_v", "_v2"]].sum().reset_index()
    cumulative = agg.groupby(keys)[["_n", "_v", "_v2"]].cumsum()
    past = cumulative.to_numpy() - agg[["_n", "_v", "_v2"]].to_numpy()
    agg["_pn"], agg["_pv"], agg["_pv2"] = past[:, 0], past[:, 1], past[:, 2]
    merged = work[keys + ["_m"]].merge(agg[keys + ["_m", "_pn", "_pv", "_pv2"]], on=keys + ["_m"], how="left")
    n = merged["_pn"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(n > 0, merged["_pv"].to_numpy() / n, np.nan)
        var = np.where(n > 1, (merged["_pv2"].to_numpy() / n - mean ** 2) * n / (n - 1), np.nan)
    return pd.DataFrame({"n": n, "mean": mean, "var": np.maximum(var, 0.0)}, index=frame.index)


def shrink(child_mean: np.ndarray, child_n: np.ndarray, parent_mean: np.ndarray, k: float) -> np.ndarray:
    """階層縮小: (n*child + k*parent) / (n + k)。child が無ければ parent をそのまま返す。"""
    child_n = np.nan_to_num(child_n, nan=0.0)
    child = np.where(child_n > 0, child_mean, 0.0)
    return np.where(np.isfinite(parent_mean), (child_n * child + k * parent_mean) / (child_n + k),
                    np.where(child_n > 0, child_mean, np.nan))


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return float("nan")
    values, weights = values[ok], weights[ok]
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    half = 0.5 * cumulative[-1]
    index = int(np.searchsorted(cumulative, half, side="left"))
    if abs(cumulative[index] - half) < 1e-12 and index + 1 < len(values):
        return float(0.5 * (values[index] + values[index + 1]))
    return float(values[index])


def robust_sigma(values: np.ndarray) -> float:
    """MAD から標準偏差相当(1.4826*MAD)。"""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(values - np.median(values))))
