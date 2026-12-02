"""馬の基礎能力プロファイル(仕様5)。

base_ability = 標準条件での期待パフォーマンス(秒相当, 共通アンカー基準の補正走破時計)。自己ベストや直近3走平均ではなく、
経過日数で減衰する加重平均を、有効サンプル数 n_eff に応じて事前分布(年齢別の過去全馬平均)へ縮小した値:
  estimated = n_eff/(n_eff+k) * observed + k/(n_eff+k) * prior        n_eff = (Σw)^2 / Σw^2,  w = 0.5^(days/half_life)
1走の高スコアだけで高確信にしない。使うのは対象日より前の走だけ(同日以降は不使用)。
適性5軸(early_pace_tolerance 等)は実測の展開ベクトルと馬別の反応を学習する工程が必要なため未実装(NULL)。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from raceverse.review.stats import month_start, past_only_moments

APTITUDE_AXES = ("early_pace_tolerance", "late_acceleration_affinity", "long_spurt_affinity",
                 "deceleration_resistance", "pace_change_affinity")


@dataclass
class ProfileParams:
    k: float = 1.0  # 2019-2021の次走RMSEで選択(k∈{0.25,0.5,1,3,8}, 半減期∈{45,90,180,365,1000}); 2022年以降で再確認
    perf_clip: tuple = (-8.0, 6.0)  # 競走中止・時計異常などの外れ値が1走で能力を壊さないための頑健化
    half_life_days: float = 90.0
    k_position: float = 4.0
    k_late: float = 4.0
    max_support_ids: int = 5


def _estimate(values: np.ndarray, weights: np.ndarray, prior: float, k: float, clip: Optional[tuple] = None):
    if clip is not None:
        values = np.clip(values, clip[0], clip[1])
    ok = np.isfinite(values)
    if not ok.any():
        return prior, 0.0, float("nan")
    values, weights = values[ok], weights[ok]
    total = weights.sum()
    n_eff = total ** 2 / np.sum(weights ** 2)
    observed = float(np.sum(values * weights) / total)
    return n_eff / (n_eff + k) * observed + k / (n_eff + k) * prior, float(n_eff), observed


def age_prior_table(frame: pd.DataFrame) -> pd.DataFrame:
    """各走の直前時点の年齢別事前平均(月初より前の全馬の absolute_speed_figure 平均)。"""
    work = frame[["race_id", "horse_id", "date", "age", "absolute_speed_figure"]].copy()
    work["age_bucket"] = work["age"].clip(upper=6).astype(int).astype(str)
    stats = past_only_moments(work, ["age_bucket"], month_start(work["date"]), "absolute_speed_figure")
    work["prior_mean"] = stats["mean"].to_numpy()
    work["prior_std"] = np.sqrt(stats["var"].to_numpy())
    return work[["race_id", "horse_id", "prior_mean", "prior_std"]]


def pre_race_profiles(frame: pd.DataFrame, params: Optional[ProfileParams] = None) -> pd.DataFrame:
    """各走について、その走より前の履歴だけから作った能力プロファイル(リークなし)。

    frame: race_id, horse_id, date, age, absolute_speed_figure, speed_figure_uncertainty,
           position_vs_gate_residual, late_speed_vs_field_s
    """
    params = params or ProfileParams()
    priors = age_prior_table(frame)
    work = frame.merge(priors, on=["race_id", "horse_id"], how="left").sort_values(["horse_id", "date", "race_id"]).reset_index(drop=True)
    n = len(work)
    out = {name: np.full(n, np.nan) for name in (
        "base_ability_seconds", "base_uncertainty_seconds", "effective_race_count", "observed_skill_seconds",
        "early_position_ability", "late_speed_ability", "prior_races")}
    best_ids = [None] * n
    for _, index in work.groupby("horse_id", sort=False).indices.items():
        sub = work.iloc[index]
        dates = sub["date"].to_numpy().astype("datetime64[D]").astype(np.int64)
        perf = sub["absolute_speed_figure"].to_numpy(dtype=float)
        pos = sub["position_vs_gate_residual"].to_numpy(dtype=float)
        late = sub["late_speed_vs_field_s"].to_numpy(dtype=float)
        prior = sub["prior_mean"].to_numpy(dtype=float)
        std = sub["prior_std"].to_numpy(dtype=float)
        ids = sub["race_id"].to_numpy()
        for j in range(len(sub)):
            past = np.flatnonzero(dates[:j] < dates[j])
            if not np.isfinite(prior[j]):
                continue
            weights = 0.5 ** ((dates[j] - dates[past]) / params.half_life_days)
            est, n_eff, observed = _estimate(perf[past], weights, prior[j], params.k, params.perf_clip)
            row = index[j]
            out["base_ability_seconds"][row] = est
            out["effective_race_count"][row] = n_eff
            out["observed_skill_seconds"][row] = observed
            out["prior_races"][row] = len(past)
            if np.isfinite(std[j]):
                out["base_uncertainty_seconds"][row] = std[j] / np.sqrt(n_eff + params.k)
            out["early_position_ability"][row] = _estimate(pos[past], weights, 0.0, params.k_position)[0]
            out["late_speed_ability"][row] = _estimate(late[past], weights, 0.0, params.k_late)[0]
            support = past[np.argsort(-weights)[:params.max_support_ids]]
            best_ids[row] = json.dumps([str(ids[s]) for s in support])
    result = work[["race_id", "horse_id"]].copy()
    for name, values in out.items():
        result[name] = values
    result["supporting_race_ids_json"] = best_ids
    for axis in APTITUDE_AXES:
        result[axis] = np.nan
    return result


def snapshot_at(frame: pd.DataFrame, as_of: pd.Timestamp, model_version: str, params: Optional[ProfileParams] = None) -> pd.DataFrame:
    """as_of より前の履歴だけで馬別スナップショットを作る。"""
    params = params or ProfileParams()
    history = frame[frame["date"] < as_of]
    mask = history["age"].notna() & history["absolute_speed_figure"].notna()
    prior_by_age = history[mask].assign(bucket=lambda d: d["age"].clip(upper=6).astype(int)).groupby("bucket")["absolute_speed_figure"].agg(["mean", "std"])
    rows = []
    as_of_day = np.datetime64(as_of, "D").astype(np.int64)
    for horse_id, sub in history.groupby("horse_id"):
        days = sub["date"].to_numpy().astype("datetime64[D]").astype(np.int64)
        weights = 0.5 ** ((as_of_day - days) / params.half_life_days)
        latest_age = int(sub.sort_values("date")["age"].iloc[-1])
        bucket = min(latest_age, 6)
        if bucket not in prior_by_age.index:
            continue
        prior, prior_std = prior_by_age.loc[bucket, "mean"], prior_by_age.loc[bucket, "std"]
        est, n_eff, _ = _estimate(sub["absolute_speed_figure"].to_numpy(dtype=float), weights, prior, params.k, params.perf_clip)
        rows.append({
            "horse_id": horse_id, "as_of_date": as_of.strftime("%Y-%m-%d"), "model_version": model_version,
            "base_ability_seconds": est, "base_uncertainty_seconds": prior_std / np.sqrt(n_eff + params.k) if n_eff else np.nan,
            "early_position_ability": _estimate(sub["position_vs_gate_residual"].to_numpy(dtype=float), weights, 0.0, params.k_position)[0],
            "late_speed_ability": _estimate(sub["late_speed_vs_field_s"].to_numpy(dtype=float), weights, 0.0, params.k_late)[0],
            "effective_race_count": n_eff,
            "profile_confidence": n_eff / (n_eff + params.k),
            "supporting_race_ids_json": json.dumps(list(sub.sort_values("date")["race_id"].tail(params.max_support_ids))),
        })
    return pd.DataFrame(rows)
