"""A/B評価の統計処理: 開催日クラスターのペア・ブートストラップ、指標、市場との比較。

指標はすべて「開催日ごとの十分統計量」から計算し、同じ重みで再標本化してベースラインとの差の分布を作る。
AUCはプールした出走単位のAUC(点推定のみ)と、レース内で勝ち馬が負け馬より上位に評価された割合の平均(ブートストラップ可)を分けて出す。
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import roc_auc_score

N_BINS = 10
STAT_NAMES = ["races", "hits", "payout", "ll_sum", "ll_races", "top3_hits", "brier_sum", "runners", "auc_sum"] + [
    f"bin{b}_{x}" for b in range(N_BINS) for x in ("n", "p", "y")
]


def _race_stats(group: pd.DataFrame) -> list:
    probability = group["ranker_win_probability"].to_numpy(dtype=float)
    target = group["target"].to_numpy(dtype=float)
    rank = group["prediction_rank"].to_numpy()
    winners = target > 0
    top1 = rank == 1
    hit = float(target[top1].sum() > 0)
    payout = float(group["win_payout"].to_numpy(dtype=float)[top1].sum())
    top3_hit = float(target[rank <= 3].sum() > 0)
    if winners.any():
        ll = float(-np.log(np.clip(probability[winners], 1e-12, 1.0)).mean())
        wins = probability[winners]
        losses = probability[~winners]
        auc = float(np.mean([(w > losses).mean() + 0.5 * (w == losses).mean() for w in wins])) if len(losses) else np.nan
        has_winner = 1.0
    else:
        ll, auc, has_winner = 0.0, 0.0, 0.0
    return [1.0, hit, payout, ll, has_winner, top3_hit, float(((probability - target) ** 2).sum()), float(len(probability)),
            auc if np.isfinite(auc) else 0.0]


def date_statistics(predictions: pd.DataFrame) -> pd.DataFrame:
    """開催日(index)×十分統計量の行列。同じ順序の日付で全構成を揃える。"""
    frame = predictions.sort_values(["date", "race_id", "horse_id"])
    rows = {}
    for date, day in frame.groupby("date", sort=True):
        total = np.zeros(len(STAT_NAMES))
        for _, race in day.groupby("race_id", sort=False):
            total[:9] += _race_stats(race)
        probability = day["ranker_win_probability"].to_numpy(dtype=float)
        target = day["target"].to_numpy(dtype=float)
        index = np.minimum((probability * N_BINS).astype(int), N_BINS - 1)
        for b in range(N_BINS):
            mask = index == b
            total[9 + 3 * b: 12 + 3 * b] = [mask.sum(), probability[mask].sum(), target[mask].sum()]
        rows[date] = total
    return pd.DataFrame.from_dict(rows, orient="index", columns=STAT_NAMES)


def metrics_from_sums(sums: np.ndarray) -> Dict[str, np.ndarray]:
    """sums: (..., K) の合計統計量から指標を計算する(再標本化にも使えるようベクトル化)。"""
    s = {name: sums[..., i] for i, name in enumerate(STAT_NAMES)}
    n_bin = np.stack([s[f"bin{b}_n"] for b in range(N_BINS)], axis=-1)
    p_bin = np.stack([s[f"bin{b}_p"] for b in range(N_BINS)], axis=-1)
    y_bin = np.stack([s[f"bin{b}_y"] for b in range(N_BINS)], axis=-1)
    total = np.maximum(n_bin.sum(axis=-1), 1)
    ece = np.abs(p_bin - y_bin).sum(axis=-1) / total
    return {
        "hit_rate_pct": s["hits"] / s["races"] * 100,
        "roi_pct": s["payout"] / (s["races"] * 100) * 100,
        "winner_logloss": s["ll_sum"] / s["ll_races"],
        "top3_hit_rate_pct": s["top3_hits"] / s["races"] * 100,
        "brier": s["brier_sum"] / s["runners"],
        "auc_macro_race": s["auc_sum"] / s["ll_races"],
        "ece_10bins": ece,
    }


def point_metrics(predictions: pd.DataFrame, date_stats: pd.DataFrame) -> Dict[str, float]:
    metrics = {k: float(v) for k, v in metrics_from_sums(date_stats.to_numpy().sum(axis=0)).items()}
    metrics["races"] = int(date_stats["races"].sum())
    metrics["auc_pooled"] = float(roc_auc_score(predictions["target"].to_numpy(dtype=int), predictions["ranker_win_probability"].to_numpy(dtype=float)))
    top1 = predictions[predictions["prediction_rank"] == 1]
    payouts = np.sort(top1["win_payout"].to_numpy(dtype=float))[::-1]
    metrics["roi_ex_top3_payouts_pct"] = float(payouts[3:].sum() / (len(top1) * 100) * 100)
    return metrics


def bootstrap_counts(n_dates: int, reps: int = 20000, seed: int = 20261123) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n_dates, np.full(n_dates, 1.0 / n_dates), size=reps).astype(np.float64)


def paired_delta(counts: np.ndarray, base: pd.DataFrame, other: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """other − base の差(point, 95%区間, 両側p)。logloss/brier/ece は負が改善。"""
    base_sums = counts @ base.to_numpy()
    other_sums = counts @ other.to_numpy()
    base_m, other_m = metrics_from_sums(base_sums), metrics_from_sums(other_sums)
    point_base = metrics_from_sums(base.to_numpy().sum(axis=0))
    point_other = metrics_from_sums(other.to_numpy().sum(axis=0))
    out = {}
    for name in base_m:
        diff = other_m[name] - base_m[name]
        out[name] = {
            "delta": float(point_other[name] - point_base[name]),
            "ci_lo": float(np.quantile(diff, 0.025)), "ci_hi": float(np.quantile(diff, 0.975)),
            "p_two_sided": float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))),
        }
    return out


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    m = len(p_values)
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def market_probability(frame: pd.DataFrame) -> np.ndarray:
    """確定単勝オッズ由来の市場勝率(レース内で正規化)。オッズは事後値で予測入力には使わない比較専用。"""
    raw = 10.0 / frame["odds"].to_numpy(dtype=float)
    total = pd.Series(raw, index=frame.index).groupby(frame["race_id"]).transform("sum").to_numpy()
    return raw / total


def conditional_logit(columns: np.ndarray, race_index: np.ndarray, winner: np.ndarray) -> Tuple[np.ndarray, float]:
    """レース内ソフトマックスの条件付きロジット(列=log確率)。係数と最大対数尤度。"""
    from scipy.optimize import minimize

    order = np.argsort(race_index, kind="stable")
    x, race, win = columns[order], race_index[order], winner[order]
    starts = np.r_[0, np.flatnonzero(np.diff(race)) + 1]

    def negative_ll(beta):
        u = x @ beta
        shift = np.maximum.reduceat(u, starts)
        shifted = u - np.repeat(shift, np.diff(np.r_[starts, len(u)]))
        log_denominator = np.log(np.add.reduceat(np.exp(shifted), starts))
        return -(win * (shifted - np.repeat(log_denominator, np.diff(np.r_[starts, len(u)])))).sum()

    result = minimize(negative_ll, x0=np.zeros(x.shape[1]), method="BFGS")
    return result.x, float(-result.fun)


def information_beyond(frame_a0: pd.DataFrame, frame_cfg: pd.DataFrame) -> Dict[str, float]:
    """市場とA0に加えて構成cfgの勝率が追加情報を持つか(尤度比検定、自由度1)。"""
    merged = frame_a0[["race_id", "horse_id", "target", "odds", "ranker_win_probability"]].merge(
        frame_cfg[["race_id", "horse_id", "ranker_win_probability"]], on=["race_id", "horse_id"], suffixes=("_a0", "_cfg"))
    race = pd.factorize(merged["race_id"])[0]
    winner = merged["target"].to_numpy(dtype=float)
    log_market = np.log(np.clip(market_probability(merged), 1e-9, 1))
    log_a0 = np.log(np.clip(merged["ranker_win_probability_a0"].to_numpy(dtype=float), 1e-9, 1))
    log_cfg = np.log(np.clip(merged["ranker_win_probability_cfg"].to_numpy(dtype=float), 1e-9, 1))
    beta_market_a0, ll_market_a0 = conditional_logit(np.column_stack([log_market, log_a0]), race, winner)
    beta_all, ll_all = conditional_logit(np.column_stack([log_market, log_a0, log_cfg]), race, winner)
    _, ll_market = conditional_logit(log_market[:, None], race, winner)
    _, ll_market_cfg = conditional_logit(np.column_stack([log_market, log_cfg]), race, winner)
    statistic = max(2 * (ll_all - ll_market_a0), 0.0)
    return {
        "beta_market_with_a0": float(beta_market_a0[0]), "beta_a0_with_market": float(beta_market_a0[1]),
        "beta_market_all": float(beta_all[0]), "beta_a0_all": float(beta_all[1]), "beta_cfg_all": float(beta_all[2]),
        "ll_market_only": ll_market, "ll_market_plus_a0": ll_market_a0, "ll_market_plus_cfg": ll_market_cfg, "ll_market_a0_cfg": ll_all,
        "lr_stat_cfg_beyond_market_and_a0": statistic, "lr_p_value": float(scipy_stats.chi2.sf(statistic, 1)),
    }
