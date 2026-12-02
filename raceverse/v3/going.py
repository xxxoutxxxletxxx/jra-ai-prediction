"""馬場4区分(良・稍重・重・不良)の馬場適性。階層縮小で履歴不足を平均適性と確定しない。

y_i = 過去走の期待超過(回顧v2と同じ)。対象走の直前までの走だけを、半減期365日の重みで集計する。
  L2 = 芝/ダ全体       Σw y / (Σw + K)                       (0へ縮小)
  L1 = 芝ダ×{良 | 道悪}  (Σ_g w y + K L2) / (Σ_g w + K)         (L2へ縮小)
  L0 = 芝ダ×馬場区分      (Σ_g w y + K parent) / (Σ_g w + K)     parent: 良=L1良 / 稍重=L1良とL1道悪の平均 / 重・不良=L1道悪
n = L0区分の重み付き件数、se = sigma / sqrt(n + K)。履歴ゼロなら適性は親の値のまま、n=0。
シナリオごとに4列(`v3_going_apt_s1..s4`)を、その走の芝/ダに合わせて出す。確定馬場は使わない。
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from raceverse.v3.data import day_numbers, decay_matrix

GOING_LABELS = {1: "良", 2: "稍重", 3: "重", 4: "不良"}
HALF_LIFE_DAYS = 365.0
K_SHRINK = 10.0
SIGMA_Y = 1.4  # 期待超過yの標準偏差の目安(秒相当。docs/review_model_validation.md の次走RMSEに近い)


def _horse_going(day: np.ndarray, y: np.ndarray, surf: np.ndarray, going: np.ndarray,
                 k: float = K_SHRINK, half_life: float = HALF_LIFE_DAYS) -> Dict[str, np.ndarray]:
    """1頭分。戻り値は各 [T, 4]: apt, n(重み付き件数)。対象Tは同じ馬の全走(各走の直前までを使う)。"""
    w = decay_matrix(day, half_life)
    valid = np.isfinite(y) & (surf >= 0) & (going >= 1) & (going <= 4)
    yv = np.where(valid, y, 0.0)
    apt = np.full((len(day), 2, 4), np.nan)
    cnt = np.zeros((len(day), 2, 4))
    for s in (0, 1):
        ms = valid & (surf == s)
        l2 = (w @ (ms * yv)) / (w @ ms + k)
        firm, wet = ms & (going == 1), ms & (going >= 2)
        l1_firm = (w @ (firm * yv) + k * l2) / (w @ firm + k)
        l1_wet = (w @ (wet * yv) + k * l2) / (w @ wet + k)
        parents = {1: l1_firm, 2: 0.5 * (l1_firm + l1_wet), 3: l1_wet, 4: l1_wet}
        for g in (1, 2, 3, 4):
            mg = ms & (going == g)
            den = w @ mg
            apt[:, s, g - 1] = (w @ (mg * yv) + k * parents[g]) / (den + k)
            cnt[:, s, g - 1] = den
    return {"apt": apt, "n": cnt}


def going_scenario_features(runs: pd.DataFrame, k: float = K_SHRINK, half_life: float = HALF_LIFE_DAYS,
                            sigma: float = SIGMA_Y) -> pd.DataFrame:
    """runs: build_runs の出力(horse_id, date, y, surf_idx, going)。戻り値: race_id, horse_id,
    v3_going_apt_s{1..4}, v3_going_n_s{1..4}, v3_going_se_s{1..4}(その走の芝/ダ別)。"""
    runs = runs.reset_index(drop=True)
    n = len(runs)
    apt_out = np.full((n, 4), np.nan)
    cnt_out = np.full((n, 4), np.nan)
    days = day_numbers(runs["date"])
    y = runs["y"].to_numpy(dtype=float)
    surf = runs["surf_idx"].to_numpy()
    going = runs["going"].fillna(0).to_numpy(dtype=float)
    for _, index in runs.groupby("horse_id", sort=False).indices.items():
        res = _horse_going(days[index], y[index], surf[index], going[index], k, half_life)
        target_surf = surf[index]
        for s in (0, 1):
            rows = index[target_surf == s]
            apt_out[rows] = res["apt"][target_surf == s, s, :]
            cnt_out[rows] = res["n"][target_surf == s, s, :]
    out = runs[["race_id", "horse_id"]].copy()
    for g in range(1, 5):
        out[f"v3_going_apt_s{g}"] = apt_out[:, g - 1]
        out[f"v3_going_n_s{g}"] = cnt_out[:, g - 1]
        out[f"v3_going_se_s{g}"] = sigma / np.sqrt(cnt_out[:, g - 1] + k)
    return out


def select_scenario(features: pd.DataFrame, scenario: pd.Series) -> pd.DataFrame:
    """シナリオ(1..4)に対応する列を `v3_going_apt/_n/_se` として取り出す。無効なシナリオはNaN。"""
    scenario = pd.to_numeric(scenario, errors="coerce").to_numpy()
    out = pd.DataFrame(index=features.index)
    for name in ("apt", "n", "se"):
        stacked = np.stack([features[f"v3_going_{name}_s{g}"].to_numpy(dtype=float) for g in range(1, 5)], axis=1)
        idx = np.clip(np.nan_to_num(scenario, nan=1).astype(int) - 1, 0, 3)
        values = stacked[np.arange(len(features)), idx]
        out[f"v3_going_{name}"] = np.where(np.isin(scenario, [1, 2, 3, 4]), values, np.nan)
    return out


def going_prior(races: pd.DataFrame, k: float = 5.0) -> pd.DataFrame:
    """予測時点で使える馬場4区分の事前確率(馬場を言い当てる問題の基準)。
    各レースについて、対象月より前の同じ(競馬場, 芝ダ, 月)の馬場頻度を、(芝ダ, 月)全体の頻度へ縮小した確率。
    戻り値: race_id, going_p1..p4。天気予報などは使わない(使える情報がDBに無い)。"""
    work = races[["race_id", "date", "track", "surface", "going"]].copy()
    work["month"] = pd.to_datetime(work["date"]).dt.month
    work["m"] = pd.to_datetime(work["date"]).dt.to_period("M").dt.start_time
    work = work[work["going"].isin([1, 2, 3, 4])]
    out = []
    for keys in (["surface", "month"], ["track", "surface", "month"]):
        counts = pd.get_dummies(work["going"].astype(int)).reindex(columns=[1, 2, 3, 4], fill_value=0).astype(float)
        counts.columns = [f"c{g}" for g in (1, 2, 3, 4)]
        agg = pd.concat([work[keys + ["m"]], counts], axis=1).groupby(keys + ["m"], sort=True).sum().reset_index()
        cum = agg.groupby(keys)[[f"c{g}" for g in (1, 2, 3, 4)]].cumsum()
        past = cum.to_numpy() - agg[[f"c{g}" for g in (1, 2, 3, 4)]].to_numpy()
        for j, g in enumerate((1, 2, 3, 4)):
            agg[f"p{g}_{len(keys)}"] = past[:, j]
        out.append(agg.drop(columns=[f"c{g}" for g in (1, 2, 3, 4)]))
    base = races[["race_id", "date", "track", "surface"]].copy()
    base["month"] = pd.to_datetime(base["date"]).dt.month
    base["m"] = pd.to_datetime(base["date"]).dt.to_period("M").dt.start_time
    base = base.merge(out[0], on=["surface", "month", "m"], how="left").merge(out[1], on=["track", "surface", "month", "m"], how="left")
    parent = np.stack([base[f"p{g}_2"].fillna(0).to_numpy() for g in (1, 2, 3, 4)], axis=1) + 1.0  # Laplace
    parent = parent / parent.sum(axis=1, keepdims=True)
    child = np.stack([base[f"p{g}_3"].fillna(0).to_numpy() for g in (1, 2, 3, 4)], axis=1)
    prob = (child + k * parent) / (child.sum(axis=1, keepdims=True) + k)
    result = base[["race_id"]].copy()
    for j, g in enumerate((1, 2, 3, 4)):
        result[f"going_p{g}"] = prob[:, j]
    return result.drop_duplicates("race_id")
