"""斤量補正(仕様4.2の未実装項目)。

同じ馬の連続2走(間隔 MAX_GAP_DAYS 日以内)の「時計指数の差 / 基準時計」を「斤量の差(kg)」へ回帰する一階差分で係数 b を推定する。
馬ごとの固定効果が差分で消えるため、能力差(重い斤量を背負うのは強い馬)に引きずられない。
単位は「基準時計に対する割合 / kg」(距離が長いほど秒では大きくなる)。b < 0 = 重いほど遅い。

係数は月次walk-forward: 対象月の月初より前に両走が終わっているペアだけで推定する(未来を使わない)。
ペア数が MIN_PAIRS 未満、または b >= 0(重いほど速いという符号は物理的にあり得ず交絡の疑い)の月は未推定(NaN)にする。

斤量補正済み指数は標準斤量 REFERENCE_WEIGHT_KG へ揃えたもの:
  weight_adjustment_s            = -b * (W - W_ref) * T_ref(cond, anchor)      重い馬ほど加算
  absolute_speed_figure_w55      = absolute_speed_figure + weight_adjustment_s  (未推定の間は補正なし = 元の指数)
既存の absolute_speed_figure は変更しない(別列)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from raceverse.review.stats import month_start

REFERENCE_WEIGHT_KG = 55.0
MAX_GAP_DAYS = 70
MAX_ABS_FIGURE_DIFF_S = 6.0
MIN_PAIRS = 5000


def consecutive_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """同一馬の連続2走(間隔 MAX_GAP_DAYS 日以内)の差分。frame: horse_id, date, weight_carried, absolute_speed_figure, ref_time_anchor_s"""
    work = frame[["horse_id", "date", "weight_carried", "absolute_speed_figure", "ref_time_anchor_s"]].copy()
    work["frac"] = work["absolute_speed_figure"] / work["ref_time_anchor_s"]
    work = work[np.isfinite(work["frac"]) & work["weight_carried"].notna()].sort_values(["horse_id", "date"])
    grouped = work.groupby("horse_id", sort=False)
    pairs = pd.DataFrame({
        "date": work["date"].to_numpy(),
        "dy": (work["frac"] - grouped["frac"].shift()).to_numpy(),
        "dw": (work["weight_carried"] - grouped["weight_carried"].shift()).to_numpy(),
        "gap_days": (work["date"] - grouped["date"].shift()).dt.days.to_numpy(),
        "fig_diff": (work["absolute_speed_figure"] - grouped["absolute_speed_figure"].shift()).to_numpy(),
    })
    keep = (pairs["gap_days"] > 0) & (pairs["gap_days"] <= MAX_GAP_DAYS) & (pairs["fig_diff"].abs() <= MAX_ABS_FIGURE_DIFF_S) \
        & np.isfinite(pairs["dw"]) & np.isfinite(pairs["dy"])
    return pairs[keep].reset_index(drop=True)[["date", "dy", "dw"]]


def monthly_weight_coefficients(pairs: pd.DataFrame, months: pd.Series) -> pd.DataFrame:
    """months の各月について、その月の月初より前のペアだけで推定した係数。返り値の列: month, coef, se, n_pairs"""
    months = pd.Series(month_start(pd.Series(pd.to_datetime(months).to_numpy())).unique()).sort_values().reset_index(drop=True)
    if pairs.empty:
        return pd.DataFrame({"month": months, "coef": np.nan, "se": np.nan, "n_pairs": 0.0})
    pair_month = month_start(pairs["date"]).to_numpy()
    sums = pd.DataFrame({
        "m": pair_month, "n": 1.0, "xy": (pairs["dw"] * pairs["dy"]).to_numpy(),
        "xx": (pairs["dw"] ** 2).to_numpy(), "yy": (pairs["dy"] ** 2).to_numpy()})
    monthly = sums.groupby("m").sum().sort_index()
    rows = []
    for month in months:
        past = monthly[monthly.index < month.to_datetime64()].sum()
        n, xy, xx, yy = float(past["n"]), float(past["xy"]), float(past["xx"]), float(past["yy"])
        coef = se = np.nan
        if n >= MIN_PAIRS and xx > 0:
            coef = xy / xx
            se = float(np.sqrt(max(yy - coef * xy, 0.0) / (n - 1) / xx))
            if coef >= 0:
                coef = se = np.nan
        rows.append({"month": month, "coef": coef, "se": se, "n_pairs": n})
    return pd.DataFrame(rows)


def weight_adjustment(frame: pd.DataFrame, coefficients: pd.DataFrame) -> pd.DataFrame:
    """frame: date, weight_carried, ref_time_anchor_s, absolute_speed_figure。coefficients は monthly_weight_coefficients の返り値。"""
    coef_by_month = coefficients.set_index("month")["coef"]
    coef = month_start(frame["date"]).map(coef_by_month).to_numpy(dtype=float)
    weight = frame["weight_carried"].to_numpy(dtype=float)
    adjustment = -coef * (weight - REFERENCE_WEIGHT_KG) * frame["ref_time_anchor_s"].to_numpy(dtype=float)
    out = pd.DataFrame(index=frame.index)
    out["weight_carried_kg"] = weight
    out["weight_adjustment_s"] = adjustment
    out["absolute_speed_figure_w55"] = frame["absolute_speed_figure"].to_numpy(dtype=float) + np.nan_to_num(adjustment, nan=0.0)
    return out
