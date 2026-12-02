"""購入レースの絞り込みを、過去データで選んで次の年で検証する(walk-forward)方法で評価する。

入力: 1勝クラス除外学習の予測(exclude_class1_20261120/predictions.parquet)。1勝クラスは評価対象外。
- 購入時に分かる情報(予測勝率・2位との差・レース条件)だけで絞り込む。確定オッズを使う分析は別枠にして明記する。
- 検証年Yごとに、Y年より前のデータだけでルールを選び、Y年に当てる。
"""

from __future__ import annotations

import argparse
import itertools
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "reports/raceverse_v3/exclude_class1_20261120/predictions.parquet"
DB = ROOT / "data/raw/race.db"
OUT = ROOT / "reports/raceverse_v3/bet_selection_20261120"
KEYS = ["idYear", "idMonthDay", "idJyoCD", "idKaiji", "idNichiji", "idRaceNum"]
CLASS_LABELS = {"class2": "2勝", "class3": "3勝", "open": "オープン", "listed": "リステッド", "g1": "G1", "g2": "G2", "g3": "G3"}
P1_THRESHOLDS = [0.0, 0.2, 0.25, 0.3, 0.35, 0.4]
GAP_THRESHOLDS = [0.0, 0.03, 0.06, 0.10, 0.15]
MIN_TRAIN_BETS = 400
EXCLUDE_MIN_N, EXCLUDE_ROI = 100, 75.0
TEST_YEARS = [2023, 2024, 2025, 2026]
CATEGORY_DIMENSIONS = ["クラス", "芝ダ距離", "頭数帯", "競馬場"]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = ["race_id", "date", "class_label", "racecourse", "surface", "field_size", "prediction_rank",
               "ranker_win_probability", "target", "win_payout", "win_odds", "popularity"]
    runners = pd.read_parquet(PREDICTIONS, columns=columns)
    runners = runners[runners["class_label"] != "class1"].copy()
    runners["date"] = pd.to_datetime(runners["date"])
    implied = 1.0 / runners["win_odds"]
    runners["market_prob"] = implied / implied.groupby(runners["race_id"]).transform("sum")

    ordered = runners.sort_values(["race_id", "prediction_rank"])
    top = ordered[ordered["prediction_rank"] == 1].set_index("race_id")
    second = ordered[ordered["prediction_rank"] == 2].set_index("race_id")
    top["p1"] = top["ranker_win_probability"]
    top["gap"] = top["p1"] - second["ranker_win_probability"].reindex(top.index)

    query = f"SELECT {', '.join(KEYS)}, Kyori FROM NL_RA_RACE WHERE idYear BETWEEN '2021' AND '2026'"
    with sqlite3.connect(f"{DB.as_uri()}?mode=ro", uri=True) as connection:
        meta = pd.read_sql_query(query, connection)
    meta["race_id"] = meta[KEYS].astype(str).agg("-".join, axis=1)
    top = top.join(meta.set_index("race_id")["Kyori"].astype(int).rename("distance"))
    top["クラス"] = top["class_label"].map(CLASS_LABELS)
    distance = pd.cut(top["distance"], [0, 1200, 1600, 2000, 2400, np.inf],
                      labels=["〜1200", "1300-1600", "1700-2000", "2100-2400", "2500+"]).astype(str)
    top["芝ダ距離"] = top["surface"].map({"turf": "芝", "dirt": "ダ"}) + distance
    top["頭数帯"] = pd.cut(top["field_size"], [0, 10, 13, 16, np.inf], labels=["〜10", "11-13", "14-16", "17+"]).astype(str)
    top["競馬場"] = top["racecourse"]
    top["year"] = top["date"].dt.year
    if top[["クラス", "芝ダ距離", "頭数帯", "競馬場", "gap"]].isna().any().any():
        raise ValueError("race attribute missing")
    return runners, top


def roi(frame: pd.DataFrame) -> float:
    return float(frame["win_payout"].sum() / (len(frame) * 100) * 100) if len(frame) else float("nan")


def apply_rule(frame: pd.DataFrame, rule: dict) -> pd.Series:
    mask = (frame["p1"] >= rule["p1"]) & (frame["gap"] >= rule["gap"])
    for dimension, values in rule.get("exclude", {}).items():
        mask &= ~frame[dimension].isin(values)
    return mask


def learn_exclusions(train: pd.DataFrame) -> dict[str, list[str]]:
    excluded: dict[str, list[str]] = {}
    for dimension in CATEGORY_DIMENSIONS:
        stats = train.groupby(dimension).agg(n=("win_payout", "size"), payout=("win_payout", "sum"))
        stats["roi"] = stats["payout"] / (stats["n"] * 100) * 100
        bad = stats[(stats["n"] >= EXCLUDE_MIN_N) & (stats["roi"] < EXCLUDE_ROI)].index.tolist()
        if bad:
            excluded[dimension] = bad
    return excluded


def select_rule(train: pd.DataFrame, with_exclusions: bool) -> dict:
    exclusions = learn_exclusions(train) if with_exclusions else {}
    best, best_roi = None, -np.inf
    for p1, gap in itertools.product(P1_THRESHOLDS, GAP_THRESHOLDS):
        rule = {"p1": p1, "gap": gap, "exclude": exclusions}
        selected = train[apply_rule(train, rule)]
        if len(selected) < MIN_TRAIN_BETS:
            continue
        value = roi(selected)
        if value > best_roi:
            best, best_roi = rule, value
    if best is None:
        raise RuntimeError("no rule satisfies the minimum bet count")
    return {**best, "train_roi": best_roi}


def walk_forward(top: pd.DataFrame, with_exclusions: bool) -> tuple[pd.DataFrame, list[dict]]:
    parts, rules = [], []
    for year in TEST_YEARS:
        train, test = top[top["year"] < year], top[top["year"] == year]
        rule = select_rule(train, with_exclusions)
        picked = test[apply_rule(test, rule)]
        parts.append(picked)
        rules.append({"test_year": year, **{k: v for k, v in rule.items()}, "train_bets": int(apply_rule(train, rule).sum()),
                      "test_bets": len(picked), "test_races": len(test), "test_roi": roi(picked), "all_roi": roi(test)})
    return pd.concat(parts), rules


def paired_bootstrap(top: pd.DataFrame, picked: pd.DataFrame, reps: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """選択ルールで買った場合 − 評価期間の全レースを買った場合 の回収率差(開催日クラスター)。"""
    test = top[top["year"].isin(TEST_YEARS)]
    flag = test.index.isin(picked.index)
    dates = test["date"].to_numpy()
    unique = pd.unique(dates)
    index_by_date = {d: np.flatnonzero(dates == d) for d in unique}
    payout = test["win_payout"].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        idx = np.concatenate([index_by_date[unique[i]] for i in rng.integers(0, len(unique), len(unique))])
        chosen = idx[flag[idx]]
        if len(chosen) == 0:
            continue
        diffs.append(payout[chosen].sum() / (len(chosen) * 100) * 100 - payout[idx].sum() / (len(idx) * 100) * 100)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs)), float(low), float(high)


def table(frame: pd.DataFrame, column: str, bins=None) -> pd.DataFrame:
    key = pd.cut(frame[column], bins, right=False) if bins is not None else frame[column]
    rows = []
    for label, group in frame.groupby(key, observed=True):
        rows.append({"band": str(label), "bets": len(group), "hit_rate_pct": group["target"].mean() * 100,
                     "predicted_pct": group["p1"].mean() * 100, "roi_pct": roi(group)})
    return pd.DataFrame(rows)


# ---- 勝率の見直し: モデル勝率と市場勝率の合成 ----

def fit_blend(runners: pd.DataFrame) -> np.ndarray:
    """score = a*log(model) + b*log(market) のレース内softmaxで、勝ち馬の対数尤度を最大化する。"""
    winners = runners.groupby("race_id")["target"].transform("sum")
    data = runners[winners == 1].sort_values("race_id")
    starts = np.flatnonzero(np.r_[True, data["race_id"].to_numpy()[1:] != data["race_id"].to_numpy()[:-1]])
    log_model = np.log(data["ranker_win_probability"].clip(1e-6).to_numpy())
    log_market = np.log(data["market_prob"].clip(1e-6).to_numpy())
    target = data["target"].to_numpy()

    def negative_log_likelihood(params):
        score = params[0] * log_model + params[1] * log_market
        shifted = score - np.maximum.reduceat(score, starts).repeat(np.diff(np.r_[starts, len(score)]))
        exp = np.exp(shifted)
        denominator = np.add.reduceat(exp, starts).repeat(np.diff(np.r_[starts, len(score)]))
        return -(shifted[target == 1] - np.log(denominator[target == 1])).sum()

    return minimize(negative_log_likelihood, x0=np.array([0.5, 0.5]), method="Nelder-Mead").x


def blend_probability(runners: pd.DataFrame, params: np.ndarray) -> pd.Series:
    score = params[0] * np.log(runners["ranker_win_probability"].clip(1e-6)) + params[1] * np.log(runners["market_prob"].clip(1e-6))
    exp = np.exp(score - score.groupby(runners["race_id"]).transform("max"))
    return exp / exp.groupby(runners["race_id"]).transform("sum")


def winner_logloss(runners: pd.DataFrame, column: str) -> float:
    winners = runners[runners["target"] == 1]
    counts = winners.groupby("race_id").size()
    winners = winners[winners["race_id"].isin(counts[counts == 1].index)]
    return float(-np.log(winners[column].clip(1e-6)).mean())


def blend_walk_forward(runners: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    runners = runners.copy()
    runners["year"] = runners["date"].dt.year
    rows, evaluated = [], []
    for year in TEST_YEARS:
        params = fit_blend(runners[runners["year"] < year])
        test = runners[runners["year"] == year].copy()
        test["blend_prob"] = blend_probability(test, params)
        evaluated.append(test)
        rows.append({"test_year": year, "a_model": params[0], "b_market": params[1],
                     "logloss_model": winner_logloss(test, "ranker_win_probability"),
                     "logloss_market": winner_logloss(test, "market_prob"),
                     "logloss_blend": winner_logloss(test, "blend_prob")})
    return pd.DataFrame(rows), pd.concat(evaluated)


def blend_ev_rules(evaluated: pd.DataFrame) -> pd.DataFrame:
    """合成勝率×確定オッズ(事後)のEV閾値を固定値で当てた参考値。購入時オッズ履歴が無いため採用判断には使わない。"""
    rows = []
    evaluated = evaluated.assign(ev=evaluated["blend_prob"] * evaluated["win_odds"])
    for threshold in (None, 1.0, 1.1, 1.2, 1.3):
        picks = evaluated.loc[evaluated.groupby("race_id")["blend_prob"].idxmax()]
        if threshold is not None:
            picks = picks[picks["ev"] >= threshold]
        rows.append({"rule": "合成勝率Top1" + ("" if threshold is None else f" & EV>={threshold}"), "bets": len(picks),
                     "hit_rate_pct": picks["target"].mean() * 100, "roi_pct": roi(picks)})
    return pd.DataFrame(rows)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runners, top = load()
    test_races = top[top["year"].isin(TEST_YEARS)]
    summary = {"all_races": len(top), "oos_races": len(test_races), "oos_all_roi": roi(test_races)}

    for name, with_exclusions in (("threshold_only", False), ("threshold_plus_exclusions", True)):
        picked, rules = walk_forward(top, with_exclusions)
        mean, low, high = paired_bootstrap(top, picked)
        summary[name] = {"bets": len(picked), "hit_rate_pct": picked["target"].mean() * 100, "roi_pct": roi(picked),
                         "diff_vs_all_pt": mean, "diff_ci95": [low, high]}
        pd.DataFrame(rules).assign(exclude=lambda d: d["exclude"].map(json.dumps, na_action=None)).to_csv(
            OUT / f"walk_forward_rules_{name}.csv", index=False)

    table(top, "p1", [0, .15, .2, .25, .3, .35, .4, .5, .6, 1.01]).to_csv(OUT / "roi_by_p1.csv", index=False)
    table(top, "gap", [0, .03, .06, .1, .15, .2, .3, 1.01]).to_csv(OUT / "roi_by_gap.csv", index=False)
    for dimension in CATEGORY_DIMENSIONS:
        table(top, dimension).to_csv(OUT / f"roi_by_{dimension}.csv", index=False)

    blend, evaluated = blend_walk_forward(runners)
    blend.to_csv(OUT / "blend_walk_forward.csv", index=False)
    blend_ev_rules(evaluated).to_csv(OUT / "blend_ev_rules.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(pd.read_csv(OUT / "walk_forward_rules_threshold_only.csv").to_string(index=False))
    print(pd.read_csv(OUT / "walk_forward_rules_threshold_plus_exclusions.csv").to_string(index=False))
    print(blend.round(4).to_string(index=False))
    print(pd.read_csv(OUT / "blend_ev_rules.csv").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
