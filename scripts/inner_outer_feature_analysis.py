"""追加特徴量の相関・利用可能率・寄与度(LightGBM gain)を出力する。探索期間(2021-09〜2026-08)の評価行だけで集計する。"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from lightgbm import LGBMRanker  # noqa: E402

from raceverse.inner_outer.ab_harness import GROUP_LABELS, build_frame, config_features  # noqa: E402
from raceverse.inner_outer.asof_features import FEATURE_GROUPS  # noqa: E402
from src import ranker_walk_forward_backtest as wf  # noqa: E402

OUT = ROOT / "reports" / "inner_outer_ab"
EVAL_START, EVAL_END = pd.Timestamp("2021-09-01"), pd.Timestamp("2026-09-01")
KEY_FEATURES = {
    "bias": ["ob_bias_w3", "ob_benefit_grp_w3", "ob_benefit_gate_w3"],
    "lane": ["la_lb_mean_w3", "la_lb_max_w3", "la_rel_c4_w3", "la_outer_c4_w3", "la_shift_w3", "la_gate_minus_grp_w3"],
    "dist": ["ed_total_w3", "ed_c34_w3", "ed_rel_w3"],
    "incid": ["bx_c4_w3", "bx_frac_w3", "bx_wide_c4_w3"],
}
PRESENT = {"bias": "ob_bias_w3", "lane": "la_lb_mean_w3", "dist": "ed_total_w3", "incid": "bx_frac_w3"}


def main() -> None:
    frame, base = build_frame(EVAL_END)
    evaluation = frame[frame["date"].ge(EVAL_START) & frame["date"].lt(EVAL_END)].copy()
    a0 = pd.read_parquet(OUT / "predictions" / "exploration" / "A0.parquet")[["race_id", "horse_id", "ranker_score"]]
    evaluation = evaluation.merge(a0, on=["race_id", "horse_id"], how="left")
    names = [n for group in KEY_FEATURES.values() for n in group]
    rows = []
    corr = evaluation[names + ["ranker_score"]].corr()
    for g1, f1 in ((g, f) for g, fs in KEY_FEATURES.items() for f in fs):
        for g2, f2 in ((g, f) for g, fs in KEY_FEATURES.items() for f in fs):
            rows.append({"group_a": g1, "feature_a": f1, "group_b": g2, "feature_b": f2, "pearson": corr.loc[f1, f2]})
    long = pd.DataFrame(rows)
    long.to_csv(OUT / "inner_outer_ab_correlations.csv", index=False, encoding="utf-8-sig")
    cross = long[long["group_a"] != long["group_b"]]
    overlap = cross.groupby(["group_a", "group_b"])["pearson"].agg(lambda s: s.abs().max()).reset_index(name="max_abs_corr_between_groups")
    ability = pd.DataFrame([{"feature": f, "corr_with_A0_ranker_score": corr.loc[f, "ranker_score"]} for f in names])
    coverage = pd.DataFrame([{"group": g, "feature": PRESENT[g], "available_share_of_runners": float(evaluation[PRESENT[g]].notna().mean()),
                              "races": int(evaluation["race_id"].nunique())} for g in KEY_FEATURES])
    overlap.to_csv(OUT / "inner_outer_ab_group_overlap.csv", index=False, encoding="utf-8-sig")
    ability.to_csv(OUT / "inner_outer_ab_corr_with_ability.csv", index=False, encoding="utf-8-sig")
    coverage.to_csv(OUT / "inner_outer_ab_coverage.csv", index=False, encoding="utf-8-sig")

    training = frame[frame["date"].lt(EVAL_END)]
    features = config_features("A1+A2+A3+A4", base)
    train_x, _ = wf.encode_train_test(training.sort_values(["race_id", "actual_rank", "horse_id"]).reset_index(drop=True), training.head(10), features)
    ordered = training.sort_values(["race_id", "actual_rank", "horse_id"]).reset_index(drop=True)
    train_x, _ = wf.encode_train_test(ordered, ordered.head(10), features)
    relevance = ordered.groupby("race_id")["actual_rank"].transform("max") - ordered["actual_rank"] + 1
    model = LGBMRanker(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 3], n_estimators=180, learning_rate=0.04, num_leaves=15,
                       max_depth=5, min_child_samples=80, reg_lambda=2.0, random_state=wf.SEED, verbosity=-1, importance_type="gain")
    model.fit(train_x, relevance.to_numpy(), group=ordered.groupby("race_id", sort=False).size().tolist())
    importance = pd.Series(model.feature_importances_, index=features)
    share = importance / importance.sum()
    group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    result = pd.DataFrame({"feature": share.index, "gain_share": share.values, "group": [group_of.get(f, "baseline109") for f in share.index]})
    result.sort_values("gain_share", ascending=False).to_csv(OUT / "inner_outer_ab_importance.csv", index=False, encoding="utf-8-sig")
    print(overlap.round(3).to_string(index=False)); print(coverage.round(3).to_string(index=False))
    print(result.groupby("group")["gain_share"].sum().round(4).to_string())
    print(ability.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
