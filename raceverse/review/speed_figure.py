"""走破時計の優秀度(仕様4.2 / 4.3 Speed & Race-Level Engine)。

用語(すべて秒。正 = 速い):
  T_ref(cond, class)   : 対象月より前の勝ち時計だけで学習した基準時計(Ridge on log(time), 馬場状態は説明変数に入れない)
  T_ref(cond, anchor)  : 同じコースを共通アンカー(1勝クラス・3歳以上)に置いた基準時計。クラス横断の絶対比較に使う
  馬場差(variant)      : その日・その競馬場・芝ダの勝ち時計残差の頑健な中心。回顧用は対象レースを除いた leave-one-race-out、
                         予測用(variant_pre)は発走前に確定していたレース(同日の先行レース+直近開催日)だけ
  T_norm = T_raw - variant_s           (variant_s > 0 は時計が掛かる馬場、引くと速くなる)
  normalized_speed_advantage_s = T_ref(cond, class) - T_norm       (= relative_to_class_figure)
  absolute_speed_figure        = T_ref(cond, anchor) - T_norm
循環参照を避けるため、対象レースの時計は自分自身の馬場差には使わない。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
import scipy.sparse as sp

from raceverse.review.classes import ANCHOR_AGE, ANCHOR_CLASS
from raceverse.review.lap_reference import course_key
from raceverse.review.stats import month_start, past_only_moments, robust_sigma, weighted_median

RIDGE_ALPHA = 2.0
MIN_TRAIN_ROWS = 500
VARIANT_SHRINK_K = 2.0
DAY_SD_FLOOR_LOG = 0.004
PRE_PREVIOUS_DAY_WEIGHT = 0.5
PRE_LOOKBACK_DAYS = 10
SIGMA_MIN_N = 30


def distance_group(distance_m: pd.Series) -> pd.Series:
    bins = [0, 1300, 1700, 2100, 2700, 10_000]
    return pd.cut(distance_m, bins=bins, labels=["d1", "d2", "d3", "d4", "d5"]).astype(str)


class _Design:
    """one-hot(コース・クラス・年齢条件) + 距離の数値項。カテゴリ語彙だけを全期間から作り、係数は学習期間のデータだけで推定する。"""

    def __init__(self, races: pd.DataFrame):
        self.encoder = OneHotEncoder(handle_unknown="ignore")
        self.encoder.fit(self._categorical(races))
        log_dist = np.log(races["distance_m"].to_numpy(dtype=float))
        self.mean, self.std = log_dist.mean(), log_dist.std()

    @staticmethod
    def _categorical(races: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "course": course_key(races).to_numpy(),
            "cls": races["class_label"].astype(str).to_numpy(),
            "age": races["age_cond"].astype(str).to_numpy(),
        })

    def transform(self, races: pd.DataFrame, class_override: Optional[str] = None,
                  age_override: Optional[str] = None) -> sp.csr_matrix:
        cats = self._categorical(races)
        if class_override is not None:
            cats["cls"] = class_override
        if age_override is not None:
            cats["age"] = age_override
        log_dist = (np.log(races["distance_m"].to_numpy(dtype=float)) - self.mean) / self.std
        turf = (races["surface"].to_numpy() == "turf").astype(float)
        numeric = np.column_stack([log_dist, log_dist ** 2, log_dist * turf, turf])
        return sp.hstack([self.encoder.transform(cats), sp.csr_matrix(numeric)], format="csr")


def walk_forward_reference(races: pd.DataFrame, target: str, first_month: pd.Timestamp,
                           alpha: float = RIDGE_ALPHA, log_target: bool = True) -> pd.DataFrame:
    """各レースに「所属月の月初より前の確定データだけ」で学習した基準値(対数)を付ける。

    返り値の列: ref_class_log, ref_anchor_log, n_train。first_month より前、または学習行不足の月はNaN。
    """
    design = _Design(races)
    y_all = pd.to_numeric(races[target], errors="coerce").to_numpy(dtype=float)
    y_all = np.log(y_all) if log_target else y_all
    valid = np.isfinite(y_all) & ~races["is_upcoming"].to_numpy() & races["class_label"].notna().to_numpy()
    months = month_start(races["date"]).to_numpy()
    out = pd.DataFrame({"ref_class_log": np.nan, "ref_anchor_log": np.nan, "n_train": 0.0}, index=races.index)
    x_all = design.transform(races)
    x_anchor = design.transform(races, class_override=ANCHOR_CLASS, age_override=ANCHOR_AGE)
    dates = races["date"].to_numpy()
    for month in sorted(pd.unique(months[months >= np.datetime64(first_month)])):
        target_rows = np.flatnonzero(months == month)
        train = np.flatnonzero(valid & (dates < month))
        if len(train) < MIN_TRAIN_ROWS or len(target_rows) == 0:
            continue
        model = Ridge(alpha=alpha, solver="sparse_cg").fit(x_all[train], y_all[train])
        out.iloc[target_rows, 0] = model.predict(x_all[target_rows])
        out.iloc[target_rows, 1] = model.predict(x_anchor[target_rows])
        out.iloc[target_rows, 2] = len(train)
    return out


@dataclass
class DayGroups:
    """(date, track, surface) ごとの勝ち時計残差。ペア比較で「2レースを除いた馬場差」を再計算するために保持する。"""
    race_ids: Dict[Tuple, np.ndarray]
    residuals: Dict[Tuple, np.ndarray]


def day_key(date, track, surface) -> Tuple:
    return (int(pd.Timestamp(date).value), str(track), str(surface))


def _day_key(races: pd.DataFrame) -> list:
    return [day_key(d, t, f) for d, t, f in zip(races["date"], races["track"], races["surface"])]


def build_day_groups(races: pd.DataFrame, residual_log: np.ndarray) -> DayGroups:
    keys = _day_key(races)
    ids: Dict[Tuple, list] = {}
    res: Dict[Tuple, list] = {}
    for key, rid, value in zip(keys, races["race_id"].to_numpy(), residual_log):
        ids.setdefault(key, []).append(rid)
        res.setdefault(key, []).append(value)
    return DayGroups({k: np.array(v, dtype=object) for k, v in ids.items()},
                     {k: np.array(v, dtype=float) for k, v in res.items()})


def shrunk_median(values: np.ndarray, k: float = VARIANT_SHRINK_K) -> Tuple[float, float, int]:
    """(馬場差(log), 不確実性(log), 参照レース数)。参照0件ならNaN。標本が少ないほど0へ縮小する。"""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), 0
    median = float(np.median(values))
    sigma = max(robust_sigma(values) if n >= 3 else 0.0, DAY_SD_FLOOR_LOG)
    shrink_factor = n / (n + k)
    return shrink_factor * median, sigma / np.sqrt(n), n


def day_variant_excluding(groups: DayGroups, key: Tuple, exclude: Tuple[str, ...]) -> Tuple[float, float, int]:
    ids = groups.race_ids.get(key)
    if ids is None:
        return float("nan"), float("nan"), 0
    keep = ~np.isin(ids, np.asarray(exclude, dtype=object))
    return shrunk_median(groups.residuals[key][keep])


def review_variants(races: pd.DataFrame, residual_log: np.ndarray, groups: DayGroups) -> pd.DataFrame:
    """回顧用の馬場差: 対象レースを除いた同日・同場・同芝ダの残差から推定(leave-one-race-out)。"""
    keys = _day_key(races)
    values = np.full((len(races), 3), np.nan)
    for i, (key, rid) in enumerate(zip(keys, races["race_id"].to_numpy())):
        values[i] = day_variant_excluding(groups, key, (rid,))
    return pd.DataFrame(values, columns=["variant_review_log", "variant_review_unc_log", "variant_review_n"], index=races.index)


def predictive_variants(races: pd.DataFrame, residual_log: np.ndarray) -> pd.DataFrame:
    """予測用の馬場差: 発走前に確定していた情報だけ。

    同日で発走時刻が先のレース(重み1)と、直近の過去開催日(同場・同芝ダ、10日以内)の全レース(重み0.5)の残差の重み付き中央値。
    発走時刻が欠損のレースは同日分を使わない。
    """
    out = np.full((len(races), 3), np.nan)
    frame = pd.DataFrame({
        "pos": np.arange(len(races)), "date": races["date"].to_numpy(), "track": races["track"].to_numpy(),
        "surface": races["surface"].to_numpy(), "post": races["post_time"].to_numpy(), "resid": residual_log,
    })
    for _, group in frame.groupby(["track", "surface"], sort=False):
        days = sorted(group["date"].unique())
        by_day = {day: group[group["date"] == day] for day in days}
        for index, day in enumerate(days):
            today = by_day[day]
            previous = None
            for back in range(index - 1, -1, -1):
                if (day - days[back]) / np.timedelta64(1, "D") > PRE_LOOKBACK_DAYS:
                    break
                previous = by_day[days[back]]
                break
            prev_values = previous["resid"].to_numpy() if previous is not None else np.array([])
            for pos, post in zip(today["pos"].to_numpy(), today["post"].to_numpy()):
                same_day = today["resid"].to_numpy()[(today["post"].to_numpy() < post)] if not pd.isna(post) else np.array([])
                values = np.concatenate([same_day, prev_values])
                weights = np.concatenate([np.ones(len(same_day)), np.full(len(prev_values), PRE_PREVIOUS_DAY_WEIGHT)])
                ok = np.isfinite(values)
                values, weights = values[ok], weights[ok]
                if len(values) == 0:
                    continue
                n_eff = weights.sum()
                median = weighted_median(values, weights)
                sigma = max(robust_sigma(values) if len(values) >= 3 else 0.0, DAY_SD_FLOOR_LOG)
                out[pos] = (n_eff / (n_eff + VARIANT_SHRINK_K) * median, sigma / np.sqrt(n_eff), len(values))
    return pd.DataFrame(out, columns=["variant_pre_log", "variant_pre_unc_log", "variant_pre_n"], index=races.index)


def log_sigma_by_group(races: pd.DataFrame, residual_after_variant: np.ndarray) -> pd.Series:
    """勝ち時計残差(馬場差除去後)の標準偏差(log)。対象月より前だけで、surface×距離帯 → 全体 の順に縮小せず fallback。"""
    frame = pd.DataFrame({
        "group": races["surface"].astype(str).to_numpy() + "|" + distance_group(races["distance_m"]).to_numpy(),
        "all": "all", "resid": residual_after_variant,
    }, index=races.index)
    month = month_start(races["date"])
    child = past_only_moments(frame, ["group"], month, "resid")
    parent = past_only_moments(frame, ["all"], month, "resid")
    sigma = np.sqrt(np.where(child["n"] >= SIGMA_MIN_N, child["var"], parent["var"]))
    return pd.Series(sigma, index=races.index, name="sigma_log")


def race_reference_table(races: pd.DataFrame, first_month: pd.Timestamp) -> pd.DataFrame:
    """レース単位: 基準時計(クラス/アンカー)・馬場差(回顧用/予測用)・sigma。"""
    ref = walk_forward_reference(races, "win_time_sec", first_month)
    win_log = np.log(pd.to_numeric(races["win_time_sec"], errors="coerce").to_numpy(dtype=float))
    residual = win_log - ref["ref_class_log"].to_numpy()
    residual = np.where(races["class_label"].notna().to_numpy(), residual, np.nan)
    groups = build_day_groups(races, residual)
    review = review_variants(races, residual, groups)
    pre = predictive_variants(races, residual)
    table = pd.concat([races[["race_id"]], ref, review, pre], axis=1)
    table["ref_time_class_s"] = np.exp(table["ref_class_log"])
    table["ref_time_anchor_s"] = np.exp(table["ref_anchor_log"])
    table["variant_review_s"] = table["ref_time_class_s"] * np.expm1(table["variant_review_log"])
    table["variant_pre_s"] = table["ref_time_class_s"] * np.expm1(table["variant_pre_log"])
    table["variant_review_unc_s"] = table["ref_time_class_s"] * table["variant_review_unc_log"]
    table["variant_pre_unc_s"] = table["ref_time_class_s"] * table["variant_pre_unc_log"]
    table["winner_residual_log"] = residual
    table["sigma_log"] = log_sigma_by_group(races, residual - table["variant_review_log"].to_numpy()).to_numpy()
    table["sigma_time_s"] = table["ref_time_class_s"] * table["sigma_log"]
    cell = pd.DataFrame({"cell": course_key(races).to_numpy() + "|" + races["class_label"].astype(str).to_numpy()
                         + "|" + races["age_cond"].astype(str).to_numpy(), "one": 1.0}, index=races.index)
    table["n_ref_cell"] = past_only_moments(cell, ["cell"], month_start(races["date"]), "one")["n"].to_numpy()
    return table


def horse_speed_figures(runs: pd.DataFrame, race_ref: pd.DataFrame) -> pd.DataFrame:
    """全出走馬の時計指数。T_norm = T_raw - variant_review_s。時計の無い馬(競走中止等)はNaN。"""
    ref = race_ref.set_index("race_id")
    frame = runs[["race_id", "horse_id", "time_sec", "finish"]].copy()
    for column in ("ref_time_class_s", "ref_time_anchor_s", "variant_review_s", "variant_pre_s",
                   "variant_review_unc_s", "sigma_time_s", "n_ref_cell"):
        frame[column] = frame["race_id"].map(ref[column])
    frame["raw_time_seconds"] = frame["time_sec"]
    frame["adjusted_time_seconds"] = frame["time_sec"] - frame["variant_review_s"]
    frame["raw_speed_advantage_s"] = frame["ref_time_class_s"] - frame["time_sec"]
    frame["normalized_speed_advantage_s"] = frame["ref_time_class_s"] - frame["adjusted_time_seconds"]
    frame["relative_to_class_figure"] = frame["normalized_speed_advantage_s"]
    frame["absolute_speed_figure"] = frame["ref_time_anchor_s"] - frame["adjusted_time_seconds"]
    frame["speed_z"] = frame["normalized_speed_advantage_s"] / frame["sigma_time_s"]
    base_unc = frame["sigma_time_s"] / np.sqrt(np.maximum(frame["n_ref_cell"], 1.0))
    frame["speed_figure_uncertainty"] = np.sqrt(frame["variant_review_unc_s"] ** 2 + base_unc ** 2)
    # 予測用馬場差で補正した時計指数(発走前に使える情報だけ)。回顧用と混ぜない。
    frame["absolute_speed_figure_pre"] = frame["ref_time_anchor_s"] - (frame["time_sec"] - frame["variant_pre_s"])
    return frame.drop(columns=["time_sec"])


def race_level_features(figures: pd.DataFrame, race_ref: pd.DataFrame) -> pd.DataFrame:
    """レースの時計水準(仕様4.3-E)。着順順に上位3頭/5頭。頭数不足はNaN。"""
    ordered = figures[figures["finish"] > 0].sort_values(["race_id", "finish"])
    rows = []
    for race_id, group in ordered.groupby("race_id", sort=False):
        absolute = group["absolute_speed_figure"].to_numpy()
        relative = group["relative_to_class_figure"].to_numpy()
        valid = np.isfinite(absolute)
        top3 = absolute[:3]
        top5 = absolute[:5]
        rel3 = relative[:3]
        sigma = group["sigma_time_s"].iloc[0]
        rows.append({
            "race_id": race_id,
            "race_winner_absolute_speed": absolute[0] if len(absolute) and np.isfinite(absolute[0]) else np.nan,
            "race_top3_absolute_speed_mean": top3.mean() if len(top3) == 3 and np.isfinite(top3).all() else np.nan,
            "race_top5_absolute_speed_median": np.median(top5) if len(top5) == 5 and np.isfinite(top5).all() else np.nan,
            "race_field_absolute_speed_mean": absolute[valid].mean() if valid.any() else np.nan,
            "race_field_absolute_speed_std": absolute[valid].std(ddof=1) if valid.sum() >= 3 else np.nan,
            "race_field_absolute_speed_iqr": (np.percentile(absolute[valid], 75) - np.percentile(absolute[valid], 25))
            if valid.sum() >= 4 else np.nan,
            "race_level_vs_class": relative[0] / sigma if len(relative) and np.isfinite(relative[0]) and sigma > 0 else np.nan,
            "race_top3_vs_class_z": rel3.mean() / sigma if len(rel3) == 3 and np.isfinite(rel3).all() and sigma > 0 else np.nan,
        })
    out = pd.DataFrame(rows)
    out["race_level_above_class_probability"] = np.nan  # 未校正のためNULL(仕様)
    return out
