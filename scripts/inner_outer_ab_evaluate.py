"""A/B予測の評価: 構成ごとの指標、ベースラインA0との差(開催日ペア・ブートストラップ20,000回)、層別、市場との比較、限界寄与。

  python scripts/inner_outer_ab_evaluate.py --tag exploration
  python scripts/inner_outer_ab_evaluate.py --tag holdout     # 判定基準(inner_outer_decision_rules.json)を固定した後にだけ実行する
単勝ROIは確定払戻を使った事後評価であり、発走前に同じオッズで買えたことを保証しない。
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from raceverse.inner_outer import ab_stats as stats  # noqa: E402
from raceverse.inner_outer.ab_harness import GROUP_LABELS, all_configs  # noqa: E402

OUT = ROOT / "reports" / "inner_outer_ab"
PRED = OUT / "predictions"
STRAT_METRICS = ["races", "hit_rate_pct", "roi_pct", "winner_logloss", "top3_hit_rate_pct"]


def load(tag: str) -> dict:
    result = {}
    for name in all_configs():
        path = PRED / tag / f"{name}.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
            frame["date"] = pd.to_datetime(frame["date"])
            result[name] = frame.sort_values(["date", "race_id", "horse_id"]).reset_index(drop=True)
    if "A0" not in result:
        raise SystemExit("A0の予測がありません")
    base_keys = result["A0"][["race_id", "horse_id"]]
    for name, frame in result.items():
        if not frame[["race_id", "horse_id"]].equals(base_keys):
            raise SystemExit(f"{name} の評価レース・馬がA0と一致しません")
    return result


def race_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for race_id, group in frame.groupby("race_id", sort=False):
        first = group.iloc[0]
        values = stats._race_stats(group)
        rows.append({
            "race_id": race_id, "date": first["date"], "year": first["date"].year, "class_label": first["class_label"],
            "surface": first["surface"], "racecourse": first["racecourse"], "distance": float(first["current_distance"]),
            "lane_cover": float((group["la_n3"] >= 1).mean()),
            **dict(zip(stats.STAT_NAMES[:9], values)),
        })
    table = pd.DataFrame(rows)
    table["distance_band"] = pd.cut(table["distance"], [0, 1200, 1600, 2000, 5000], labels=["~1200m", "1300-1600m", "1700-2000m", "2100m~"])
    table["lane_data_band"] = pd.cut(table["lane_cover"], [-0.01, 0.6, 0.8, 1.0], labels=["<60%", "60-80%", ">=80%"])
    return table


def group_metrics(table: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = table.groupby(column, observed=True)[stats.STAT_NAMES[:9]].sum()
    metrics = pd.DataFrame({
        "races": grouped["races"], "hit_rate_pct": grouped["hits"] / grouped["races"] * 100,
        "roi_pct": grouped["payout"] / (grouped["races"] * 100) * 100,
        "winner_logloss": grouped["ll_sum"] / grouped["ll_races"], "top3_hit_rate_pct": grouped["top3_hits"] / grouped["races"] * 100,
    })
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--reps", type=int, default=20000)
    args = parser.parse_args()
    predictions = load(args.tag)
    names = [n for n in all_configs() if n in predictions]
    date_stats = {n: stats.date_statistics(predictions[n]) for n in names}
    index = date_stats["A0"].index
    for n in names:
        if not date_stats[n].index.equals(index):
            raise SystemExit("開催日がA0と一致しません")
    counts = stats.bootstrap_counts(len(index), args.reps)
    rows = []
    for n in names:
        metrics = stats.point_metrics(predictions[n], date_stats[n])
        row = {"period": args.tag, "config": n, "added_indicators": "+".join(GROUP_LABELS[k] for k in n.split("+")) if n != "A0" else "none",
               "races": metrics["races"], **{k: metrics[k] for k in ("hit_rate_pct", "roi_pct", "roi_ex_top3_payouts_pct", "winner_logloss", "auc_pooled",
                                                                       "auc_macro_race", "top3_hit_rate_pct", "brier", "ece_10bins")}}
        if n != "A0":
            delta = stats.paired_delta(counts, date_stats["A0"], date_stats[n])
            for key, label in (("hit_rate_pct", "hit"), ("roi_pct", "roi"), ("winner_logloss", "logloss"), ("auc_macro_race", "auc_macro"),
                               ("top3_hit_rate_pct", "top3"), ("brier", "brier"), ("ece_10bins", "ece")):
                row.update({f"d_{label}": delta[key]["delta"], f"d_{label}_ci_lo": delta[key]["ci_lo"], f"d_{label}_ci_hi": delta[key]["ci_hi"],
                            f"p_{label}": delta[key]["p_two_sided"]})
            row["d_roi_ex_top3"] = metrics["roi_ex_top3_payouts_pct"] - rows[0]["roi_ex_top3_payouts_pct"]
            row["logloss_improvement"] = -row["d_logloss"]
        rows.append(row)
    results = pd.DataFrame(rows)
    others = results["config"] != "A0"
    results.loc[others, "p_logloss_holm_all15"] = stats.holm_adjust(results.loc[others, "p_logloss"].tolist())
    single = results["config"].isin(list(GROUP_LABELS))
    results.loc[single, "p_logloss_holm_single4"] = stats.holm_adjust(results.loc[single, "p_logloss"].tolist())
    results.to_csv(OUT / f"inner_outer_ab_results_{args.tag}.csv", index=False, encoding="utf-8-sig")

    tables = {n: race_table(predictions[n]) for n in names}
    strat = []
    for dim in ("year", "class_label", "surface", "racecourse", "distance_band", "lane_data_band"):
        base = group_metrics(tables["A0"], dim)
        for n in names:
            current = group_metrics(tables[n], dim)
            for value in current.index:
                strat.append({"period": args.tag, "dimension": dim, "value": str(value), "config": n,
                              **{m: current.loc[value, m] for m in STRAT_METRICS},
                              **{f"d_{m}": current.loc[value, m] - base.loc[value, m] for m in STRAT_METRICS[1:]}})
    pd.DataFrame(strat).to_csv(OUT / f"inner_outer_ab_stratified_{args.tag}.csv", index=False, encoding="utf-8-sig")

    market = []
    for n in names:
        if n == "A0":
            continue
        market.append({"period": args.tag, "config": n, **stats.information_beyond(predictions["A0"], predictions[n])})
    pd.DataFrame(market).to_csv(OUT / f"inner_outer_ab_market_info_{args.tag}.csv", index=False, encoding="utf-8-sig")

    marginal = []
    full = "A1+A2+A3+A4"
    if full in names:
        for key, label in GROUP_LABELS.items():
            rest = "+".join(k for k in GROUP_LABELS if k != key)
            if rest in names:
                d = stats.paired_delta(counts, date_stats[rest], date_stats[full])
                for metric in ("winner_logloss", "roi_pct", "hit_rate_pct"):
                    marginal.append({"period": args.tag, "indicator": label, "metric": metric, "full": full, "without": rest,
                                     "marginal_delta_full_minus_without": d[metric]["delta"], "ci_lo": d[metric]["ci_lo"], "ci_hi": d[metric]["ci_hi"]})
        pd.DataFrame(marginal).to_csv(OUT / f"inner_outer_ab_marginal_{args.tag}.csv", index=False, encoding="utf-8-sig")
    print(results[["config", "races", "hit_rate_pct", "roi_pct", "winner_logloss", "auc_pooled", "d_logloss", "d_logloss_ci_lo", "d_logloss_ci_hi",
                   "d_roi", "p_logloss_holm_all15"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
