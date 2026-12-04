"""調教(坂路・ウッド)の as-of 特徴量。対象レースの2日前(LAG_DAYS)までの調教だけを使う。

- 各調教のタイムは、同じコース・同じ調教師の所属(美浦/栗東)の「その日より前28日間の全馬の調教」で標準化する(z。正=速い)。
  馬場状態・季節・調教の強度の平均的な違いを、その時点で分かる範囲で打ち消す。
- 馬ごとには、直近14日の最良 z・直近の調教 z・最後の1Fの加速・自己の過去(15〜120日前)平均との差を作る。
- ウッドは2021-07-27以降のデータしかない。ウッドの列はそれ以前は欠損(0本ではない)として扱う。
- `tr_bad_flag`: 直近14日に調教がない、または最良の4Fも最後の1Fも全馬平均より1σ以上遅い(明確に調教が悪い)。
  ウッド導入前(2021-08-24より前)は、坂路が0本の走ではウッドで調整した可能性があるため欠損にする。
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

LAG_DAYS = 2
POP_WINDOW_DAYS = 28
POP_MIN_N = 200
Z_CLIP = 4.0
BAD_Z = -1.0
WOOD_COVERAGE_START = pd.Timestamp("2021-08-24")  # ウッドデータ開始(2021-07-27) + 母集団窓28日
DAY_KEY = 1 << 17
_EPOCH = np.datetime64("1970-01-01")


def _day_number(dates: pd.Series) -> np.ndarray:
    return ((dates.to_numpy().astype("datetime64[D]") - _EPOCH) / np.timedelta64(1, "D")).astype(np.int64)


def standardize_workouts(workouts: pd.DataFrame) -> pd.DataFrame:
    """各調教に z4(4F合計)・z1(最後の1F)を付ける。母集団は同グループの「その日より前28日間」。正=速い。"""
    work = workouts.copy()
    work["day"] = _day_number(work["date"])
    for name in ("t4", "t1"):
        work[f"{name}_sq"] = work[name] ** 2
    daily = work.groupby(["group", "day"]).agg(**{
        f"{name}_{stat}": (column, func)
        for name in ("t4", "t1") for stat, column, func in (("n", name, "count"), ("s", name, "sum"), ("q", f"{name}_sq", "sum"))
    })
    pieces = []
    for group, frame in daily.groupby(level=0):
        frame = frame.droplevel(0)
        full = frame.reindex(np.arange(frame.index.min(), frame.index.max() + 1), fill_value=0.0)
        rolled = full.rolling(POP_WINDOW_DAYS, min_periods=1).sum().shift(1).fillna(0.0)  # 当日を含めず前日までの28日
        out = pd.DataFrame(index=rolled.index)
        for name in ("t4", "t1"):
            n = rolled[f"{name}_n"].to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = np.where(n >= POP_MIN_N, rolled[f"{name}_s"].to_numpy() / n, np.nan)
                var = np.where(n >= POP_MIN_N, rolled[f"{name}_q"].to_numpy() / n - mean ** 2, np.nan)
            out[f"{name}_mean"], out[f"{name}_sd"] = mean, np.sqrt(np.maximum(var, 0.0))
        out["group"] = group
        pieces.append(out.reset_index(names="day"))
    population = pd.concat(pieces, ignore_index=True)
    work = work.merge(population, on=["group", "day"], how="left")
    for name in ("t4", "t1"):
        sd = work[f"{name}_sd"].where(work[f"{name}_sd"] > 0)
        work[f"z{name[1]}"] = ((work[f"{name}_mean"] - work[name]) / sd).clip(-Z_CLIP, Z_CLIP)
    return work[["horse_id", "day", "z4", "z1", "t1", "l2"]]


def _pairs(run_code: np.ndarray, run_day: np.ndarray, w_key: np.ndarray, lo_before: int, hi_before: int):
    """各走について、調教日が [run_day-hi_before, run_day-lo_before] に入る調教の (走の行番号, 調教の行番号)。"""
    lo = np.searchsorted(w_key, run_code * DAY_KEY + (run_day - hi_before), side="left")
    hi = np.searchsorted(w_key, run_code * DAY_KEY + (run_day - lo_before), side="right")
    counts = hi - lo
    run_index = np.repeat(np.arange(len(run_code)), counts)
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    return run_index, np.repeat(lo, counts) + offsets


def source_features(runs: pd.DataFrame, standardized: pd.DataFrame, codes: Dict[str, int], prefix: str, chunk: int = 150_000) -> pd.DataFrame:
    """1つの調教ソース(坂路 'h' またはウッド 'w')の特徴。列は `tr_{prefix}_*`。"""
    work = standardized.assign(code=standardized["horse_id"].map(codes).to_numpy()).dropna(subset=["code"])
    work = work.assign(key=work["code"].astype(np.int64) * DAY_KEY + work["day"]).sort_values("key", kind="stable")
    w_key, w_day = work["key"].to_numpy(), work["day"].to_numpy()
    z4, z1, t1, l2 = (work[c].to_numpy(dtype=float) for c in ("z4", "z1", "t1", "l2"))
    run_code = runs["horse_id"].map(codes).to_numpy().astype(np.int64)
    run_day = _day_number(runs["date"])
    n = len(runs)
    columns = ["n14", "n28", "days_since", "best4f_z", "best1f_z", "last4f_z", "last1f_z", "accel", "base4f_z"]
    out = {name: np.full(n, np.nan) for name in columns}
    out["n14"], out["n28"] = np.zeros(n), np.zeros(n)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        sl = slice(start, stop)
        r_idx, w_idx = _pairs(run_code[sl], run_day[sl], w_key, LAG_DAYS, LAG_DAYS + 119)
        if not len(r_idx):
            continue
        before = run_day[sl][r_idx] - w_day[w_idx]
        size = stop - start
        index = np.arange(start, stop)

        def reduce(mask, values, how):
            series = pd.Series(values[mask]).groupby(r_idx[mask])
            return getattr(series, how)()

        m14, m28, m60, base = before <= LAG_DAYS + 13, before <= LAG_DAYS + 27, before <= LAG_DAYS + 57, before >= LAG_DAYS + 14
        out["n14"][sl] = np.bincount(r_idx[m14], minlength=size)
        out["n28"][sl] = np.bincount(r_idx[m28], minlength=size)
        for name, mask, values, how in (("best4f_z", m14, z4[w_idx], "max"), ("best1f_z", m14, z1[w_idx], "max"), ("base4f_z", base, z4[w_idx], "mean")):
            result = reduce(mask, values, how)
            out[name][index[result.index.to_numpy()]] = result.to_numpy()
        counts_base = np.bincount(r_idx[base & np.isfinite(z4[w_idx])], minlength=size)
        out["base4f_z"][sl] = np.where(counts_base >= 3, out["base4f_z"][sl], np.nan)
        last = pd.Series(w_idx[m28]).groupby(r_idx[m28]).last()
        rows = index[last.index.to_numpy()]
        out["last4f_z"][rows], out["last1f_z"][rows] = z4[last.to_numpy()], z1[last.to_numpy()]
        out["accel"][rows] = l2[last.to_numpy()] - t1[last.to_numpy()]
        last60 = pd.Series(w_idx[m60]).groupby(r_idx[m60]).last()
        out["days_since"][index[last60.index.to_numpy()]] = run_day[sl][last60.index.to_numpy()] - w_day[last60.to_numpy()]
    result = pd.DataFrame(out, index=runs.index)
    result["vs_self"] = result["best4f_z"] - result["base4f_z"]
    return result.drop(columns="base4f_z").add_prefix(f"tr_{prefix}_")


def workout_features(runs: pd.DataFrame, slope: pd.DataFrame, wood: pd.DataFrame) -> pd.DataFrame:
    """runs の行ごとの調教特徴(`FEATURE_GROUPS['train']`)。runs は horse_id, date を持つ。"""
    codes = {h: i for i, h in enumerate(pd.unique(pd.concat([runs["horse_id"], slope["horse_id"], wood["horse_id"]], ignore_index=True)))}
    h = source_features(runs, standardize_workouts(slope), codes, "h")
    w = source_features(runs, standardize_workouts(wood), codes, "w")
    out = pd.DataFrame(index=runs.index)
    for name in ("n14", "n28", "days_since", "best4f_z", "best1f_z", "last4f_z", "last1f_z", "accel", "vs_self"):
        out[f"tr_h_{name}"] = h[f"tr_h_{name}"]
    covered = (runs["date"] >= WOOD_COVERAGE_START).to_numpy()
    for name in ("n14", "best4f_z", "best1f_z", "last1f_z"):
        out[f"tr_w_{name}"] = w[f"tr_w_{name}"].where(covered)
    out["tr_any_n14"] = (h["tr_h_n14"] + w["tr_w_n14"]).where(covered)
    out["tr_best_z"] = pd.concat([h["tr_h_best4f_z"], w["tr_w_best4f_z"].where(covered)], axis=1).max(axis=1)
    out["tr_best1f_z"] = pd.concat([h["tr_h_best1f_z"], w["tr_w_best1f_z"].where(covered)], axis=1).max(axis=1)
    slow = (out["tr_best_z"] <= BAD_Z) & (out["tr_best1f_z"] <= BAD_Z)
    none = np.where(covered, out["tr_any_n14"] == 0, np.where(h["tr_h_n14"] == 0, np.nan, 0.0))
    flag = np.where(pd.isna(none), np.nan, np.where((none == 1) | slow.to_numpy(), 1.0, 0.0))
    # 調教があるのに z が欠損(未計測)の走は「悪い」と断定しない
    unknown = (pd.Series(none, index=runs.index).fillna(0) == 0) & out["tr_best_z"].isna() & out["tr_best1f_z"].isna()
    out["tr_bad_flag"] = pd.Series(flag, index=runs.index).where(~unknown)
    return out
