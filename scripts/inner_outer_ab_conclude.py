"""A/B結果から、固定した判定基準(inner_outer_decision_rules.json)に従って機械的に判定し、最終レポートを生成する。

判定基準は結果を見る前に固定してあり、このスクリプトはそれを適用するだけ(後から基準を調整しない)。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from raceverse.inner_outer.ab_harness import GROUP_LABELS, all_configs  # noqa: E402

OUT = ROOT / "reports" / "inner_outer_ab"
LABEL_JA = {"bias": "馬場バイアス", "lane": "走行レーン", "dist": "距離ロス", "incid": "進路不利"}
MEASURED_REQUIRED = {"A1": False, "A2": True, "A3": True, "A4": True}
KEY_OF_GROUP = {"A1": "bias", "A2": "lane", "A3": "dist", "A4": "incid"}


def _read(name: str) -> pd.DataFrame | None:
    path = OUT / name
    return pd.read_csv(path) if path.exists() else None


def evaluate_config(config, res_e, res_h, strat_e, market_e, coverage, overlap) -> dict:
    row = res_e[res_e["config"] == config].iloc[0]
    members = config.split("+")
    groups = [KEY_OF_GROUP[m] for m in members]
    improvement = -row["d_logloss"]
    imp_lo, imp_hi = -row["d_logloss_ci_hi"], -row["d_logloss_ci_lo"]
    holm = row["p_logloss_holm_all15"]
    years = strat_e[(strat_e["dimension"] == "year") & (strat_e["config"] == config)]
    years_improved, years_total = int((years["d_winner_logloss"] < 0).sum()), len(years)
    lr_p = float(market_e[market_e["config"] == config]["lr_p_value"].iloc[0])
    cover = float(coverage[coverage["group"].isin(groups)]["available_share_of_runners"].min())
    pair_overlaps = overlap[overlap["group_a"].isin(groups) & overlap["group_b"].isin(groups)]["max_abs_corr_between_groups"]
    max_overlap = float(pair_overlaps.max()) if len(pair_overlaps) else 0.0
    measured_ok = all(not MEASURED_REQUIRED[m] for m in members)
    hold = None
    if res_h is not None and config in set(res_h["config"]):
        h = res_h[res_h["config"] == config].iloc[0]
        hold = {"improvement": -h["d_logloss"], "ci_lo": -h["d_logloss_ci_hi"], "ci_hi": -h["d_logloss_ci_lo"], "d_roi": h["d_roi"],
                "races": int(h["races"])}
    checks = {
        "探索: 有意な改善(CI下限>0かつHolm p<0.05)": bool(improvement > 0 and imp_lo > 0 and holm < 0.05),
        "探索: ROI/上位3件除外ROIが明確に悪化していない": bool(row["d_roi"] >= -1.0 and row["d_roi_ex_top3"] >= -2.0),
        "探索: 暦年6区分中4区分以上で改善": bool(years_improved >= 4),
        "市場+A0に対する追加情報(LR p<0.05)": bool(lr_p < 0.05),
        "未使用期間: 改善点>0・有意に悪化せず・ROI>=-3pt": bool(hold is not None and hold["improvement"] > 0 and hold["ci_hi"] >= 0 and hold["d_roi"] >= -3.0),
        "利用可能率80%以上": bool(cover >= 0.8),
        "他指標との最大相関0.9未満": bool(max_overlap < 0.9),
        "実測データ要件": bool(measured_ok),
    }
    significantly_worse = bool(imp_hi < 0 or (hold is not None and hold["ci_hi"] < 0))
    significant_gain = checks["探索: 有意な改善(CI下限>0かつHolm p<0.05)"]
    if significantly_worse or improvement <= 0:
        verdict = "不採用"
    elif not measured_ok and not significant_gain:
        verdict = "不採用"
    elif all(checks.values()):
        verdict = "採用"
    else:
        verdict = "保留"
    if verdict == "採用":
        confidence = "高"
    elif significant_gain and checks["探索: 暦年6区分中4区分以上で改善"]:
        confidence = "中"
    elif improvement > 0 and imp_hi > 0:
        confidence = "低(統計的に不明確)"
    else:
        confidence = "低"
    return {"config": config, "verdict": verdict, "confidence": confidence, "improvement": improvement, "imp_ci_lo": imp_lo, "imp_ci_hi": imp_hi,
            "p_holm": holm, "d_roi": row["d_roi"], "d_roi_ci_lo": row["d_roi_ci_lo"], "d_roi_ci_hi": row["d_roi_ci_hi"],
            "d_roi_ex_top3": row["d_roi_ex_top3"], "d_hit": row["d_hit"], "years_improved": years_improved, "years_total": years_total,
            "lr_p": lr_p, "coverage": cover, "max_overlap": max_overlap, "holdout": hold, "checks": checks}


def fmt_ci(v, lo, hi, digits=4, signed=True) -> str:
    sign = "+" if signed else ""
    return f"{v:{sign}.{digits}f} [{lo:{sign}.{digits}f}, {hi:{sign}.{digits}f}]"


def main() -> None:
    rules_path = OUT / "inner_outer_decision_rules.json"
    digest = hashlib.sha256(rules_path.read_bytes()).hexdigest()
    frozen = (OUT / "decision_rules.sha256").read_text().split()[0]
    if digest != frozen:
        raise SystemExit("判定基準ファイルが固定後に変更されています")
    res_e, res_h = _read("inner_outer_ab_results_exploration.csv"), _read("inner_outer_ab_results_holdout.csv")
    strat_e, market_e = _read("inner_outer_ab_stratified_exploration.csv"), _read("inner_outer_ab_market_info_exploration.csv")
    coverage, overlap = _read("inner_outer_ab_coverage.csv"), _read("inner_outer_ab_group_overlap.csv")
    configs = [c for c in all_configs() if c != "A0" and c in set(res_e["config"])]
    evaluated = {c: evaluate_config(c, res_e, res_h, strat_e, market_e, coverage, overlap) for c in configs}
    verdicts = pd.DataFrame([{k: v for k, v in e.items() if k not in ("checks", "holdout")} | {
        "holdout_improvement": (e["holdout"] or {}).get("improvement"), "holdout_ci_lo": (e["holdout"] or {}).get("ci_lo"),
        "holdout_ci_hi": (e["holdout"] or {}).get("ci_hi"), "holdout_d_roi": (e["holdout"] or {}).get("d_roi"),
        **{f"check_{i}": ok for i, ok in enumerate(e["checks"].values(), 1)}} for e in evaluated.values()])
    verdicts.to_csv(OUT / "inner_outer_ab_verdicts.csv", index=False, encoding="utf-8-sig")
    combined = pd.concat([res_e] + ([res_h] if res_h is not None else []), ignore_index=True)
    combined.to_csv(OUT / "inner_outer_ab_results.csv", index=False, encoding="utf-8-sig")
    best = max(configs, key=lambda c: evaluated[c]["improvement"])
    (OUT / "_verdict_data.json").write_text(json.dumps({"best": best, "evaluated": {k: {**v, "checks": v["checks"]} for k, v in evaluated.items()}},
                                                       ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(verdicts[["config", "verdict", "confidence", "improvement", "imp_ci_lo", "imp_ci_hi", "p_holm", "d_roi", "years_improved", "lr_p", "max_overlap"]].round(4).to_string(index=False))
    print("best:", best)


if __name__ == "__main__":
    main()
