"""日内の馬場変化(仕様4.2 `track_variant_time`)。

回顧用の馬場差(`speed_figure.review_variants`)は同日・同場・同芝ダの「日単位」の値で、日中の変化は表せない。
日中に変わることがデータから確認できるのは、レースごとに記録される馬場状態コード(1良〜4不良)の変化だけなので、
その日の中での勝ち時計残差(log)を、同日内の馬場状態コード差へ回帰して補正量を作る。

  変数: y = 勝ち時計残差 - 同日平均, x = 馬場状態コード - 同日平均 (同日・同場・同芝ダのレース内で中心化)
  係数 c_surface = Σxy/Σx² (芝ダ別・月次walk-forward: 対象月の月初より前の日だけ)
  track_variant_time_log = c_surface * (自レースのコード - 同日の他レースのコード平均)       他レースが無ければNaN
  track_variant_time_s   = T_ref(cond, class) * expm1(track_variant_time_log)                  正 = 時計が掛かる方向

回顧用の馬場差(同日の他レースの中心)へ足して使う加算分。時刻そのものの傾きも検証したが、leave-one-race-out の誤差が悪化したため採用しない
(docs/review_model_validation.md)。ダートは雨で時計が速くなる向きで係数は負になる。t値が小さい月は未推定(NaN)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from raceverse.review.stats import month_start

MIN_RACES = 1500
MIN_ABS_T = 2.0


def _going_code(going: pd.Series) -> np.ndarray:
    code = pd.to_numeric(going, errors="coerce").to_numpy(dtype=float)
    return np.where((code >= 1) & (code <= 4), code, np.nan)


def monthly_going_coefficients(races: pd.DataFrame, residual_log: np.ndarray) -> pd.DataFrame:
    """芝ダ別の月次係数。返り値の列: surface, month, coef, se, n_races。対象月より前の日だけで推定。"""
    frame = pd.DataFrame({
        "surface": races["surface"].astype(str).to_numpy(), "day": races["date"].to_numpy(), "track": races["track"].astype(str).to_numpy(),
        "gc": _going_code(races["going"]), "y": np.asarray(residual_log, dtype=float),
    })
    frame = frame[np.isfinite(frame["gc"]) & np.isfinite(frame["y"])]
    keys = ["surface", "track", "day"]
    grouped = frame.groupby(keys)
    frame = frame[grouped["y"].transform("size") >= 2]
    grouped = frame.groupby(keys)
    frame = frame.assign(x=frame["gc"] - grouped["gc"].transform("mean"), z=frame["y"] - grouped["y"].transform("mean"))
    frame["m"] = month_start(frame["day"]).to_numpy()
    frame["xy"], frame["xx"], frame["yy"] = frame["x"] * frame["z"], frame["x"] ** 2, frame["z"] ** 2
    monthly = frame.groupby(["surface", "m"])[["xy", "xx", "yy"]].sum()
    monthly["n"] = frame.groupby(["surface", "m"]).size()
    rows = []
    for surface in sorted(frame["surface"].unique()):
        sub = monthly.loc[surface].sort_index()
        for month in sorted(pd.unique(month_start(races["date"]))):
            past = sub[sub.index < month]
            n, xy, xx, yy = float(past["n"].sum()), float(past["xy"].sum()), float(past["xx"].sum()), float(past["yy"].sum())
            coef = se = np.nan
            if n >= MIN_RACES and xx > 0:
                coef = xy / xx
                se = float(np.sqrt(max(yy - coef * xy, 0.0) / (n - 1) / xx))
                if not np.isfinite(se) or se <= 0 or abs(coef / se) < MIN_ABS_T:
                    coef = np.nan
            rows.append({"surface": surface, "month": month, "coef": coef, "se": se, "n_races": n})
    return pd.DataFrame(rows)


def intraday_variants(races: pd.DataFrame, race_ref: pd.DataFrame, residual_log: np.ndarray) -> pd.DataFrame:
    """レース単位。race_ref の ref_time_class_s で秒に換算する。列: track_variant_time_log, track_variant_time_s, going_coef"""
    coefficients = monthly_going_coefficients(races, residual_log)
    table = coefficients.set_index(["surface", "month"])["coef"]
    surface = races["surface"].astype(str).to_numpy()
    month = month_start(races["date"]).to_numpy()
    coef = np.array([table.get((s, pd.Timestamp(m)), np.nan) for s, m in zip(surface, month)], dtype=float)
    gc = _going_code(races["going"])
    frame = pd.DataFrame({"surface": surface, "track": races["track"].astype(str).to_numpy(), "day": races["date"].to_numpy(), "gc": gc})
    grouped = frame.groupby(["surface", "track", "day"])["gc"]
    count = grouped.transform("count").to_numpy(dtype=float)
    total = grouped.transform("sum").to_numpy(dtype=float)
    others = np.where(count >= 2, (total - np.nan_to_num(gc)) / np.maximum(count - 1, 1), np.nan)
    log_component = coef * (gc - others)
    ref_class = races["race_id"].map(race_ref.set_index("race_id")["ref_time_class_s"]).to_numpy(dtype=float)
    return pd.DataFrame({
        "race_id": races["race_id"].to_numpy(), "track_variant_time_log": log_component,
        "track_variant_time_s": ref_class * np.expm1(log_component), "going_coef": coef}, index=races.index)
