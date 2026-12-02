"""Phase 4: 現行Ranker(固定ベースライン)に回顧特徴を足した場合の同条件 walk-forward 比較。

現行 src/ranker_walk_forward_backtest.py の関数をそのまま使い、除外条件(賞金>800万・着順あり・オッズあり)・期間・月次再学習・
温度校正を完全に同じにする。変えるのは特徴量だけ。
  baseline        : 本番86特徴(RANKER_MARGIN_CORRECTION_FEATURES)
  baseline+review : 86特徴 + 回顧の事前特徴(raceverse/review/features.py)
  review_only     : 回顧の事前特徴のみ(新baseのみ)
  baseline+review_v2        : 86特徴 + v1 + v2(斤量補正・適性。`features.V2_COLUMNS`)
  baseline+review_v2_nogoing: 上から馬場適性(rv_going_apt*)を除く(馬場状態は前日時点では予報しか分からないため)
  既に実行済みの腕の予測は PREDICTION_DIR のparquetを再利用し、summary.csv へ追記・更新する(--rerun で再計算)。
  python scripts/review_phase4_ablation.py [--months 12] [--arms baseline baseline+review review_only]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import warnings  # noqa: E402

warnings.filterwarnings("ignore")

from src.backtest import RANKER_MARGIN_CORRECTION_FEATURES  # noqa: E402
from src.ranker_walk_forward_backtest import (CALIBRATION_MONTHS, TEST_END, load_frame, metrics,  # noqa: E402
                                              monthly_walk_forward, month_starts)
from raceverse.review.features import ALL_COLUMNS, PRE_RACE_COLUMNS, PRODUCTION_COLUMNS, build_pre_race_features  # noqa: E402

OUT_DIR = ROOT / "reports" / "review" / "phase4"
PREDICTION_DIR = ROOT / "data" / "cache" / "review" / "phase4"  # 予測(約80MB)は再現可能なのでgit管理外へ


def winner_logloss(rows: pd.DataFrame) -> float:
    winners = rows[rows["target"] == 1]
    return float(-np.log(np.clip(winners["ranker_win_probability"].to_numpy(), 1e-6, 1.0)).mean())


def summarize(name: str, predictions: pd.DataFrame) -> dict:
    result = metrics(predictions)
    result.update({"arm": name, "winner_logloss": winner_logloss(predictions)})
    return result


def bootstrap_diff(a: pd.DataFrame, b: pd.DataFrame, n: int = 2000, seed: int = 0) -> dict:
    """レース単位のブートストラップで winner logloss の差(b-a)の95%区間。負なら b が良い。"""
    rng = np.random.default_rng(seed)
    wa = a[a["target"] == 1].set_index("race_id")["ranker_win_probability"]
    wb = b[b["target"] == 1].set_index("race_id")["ranker_win_probability"]
    common = wa.index.intersection(wb.index)
    diff = (-np.log(np.clip(wb.loc[common].to_numpy(), 1e-6, 1)) + np.log(np.clip(wa.loc[common].to_numpy(), 1e-6, 1)))
    samples = rng.choice(diff, size=(n, len(diff)), replace=True).mean(axis=1)
    return {"mean_diff": float(diff.mean()), "ci_low": float(np.percentile(samples, 2.5)), "ci_high": float(np.percentile(samples, 97.5)),
            "races": int(len(diff))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2021-09-01", help="評価開始月(既定は現行レポートと同じ5年窓)")
    parser.add_argument("--months", type=int, default=60)
    parser.add_argument("--arms", nargs="+", default=["baseline", "baseline+review", "review_only"])
    parser.add_argument("--rerun", action="store_true", help="保存済みの予測があっても再計算する")
    args = parser.parse_args()

    base_features = list(RANKER_MARGIN_CORRECTION_FEATURES)
    frame, base_features = load_frame(base_features)
    review = build_pre_race_features(columns=ALL_COLUMNS)
    frame = frame.merge(review, on=["race_id", "horse_id"], how="left")
    months = month_starts(pd.Timestamp(args.start), TEST_END)[:args.months]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    PRODUCTION_COLUMNS_ = list(PRODUCTION_COLUMNS)  # 本番へ渡す組(馬場適性なし)
    arms = {"baseline": base_features, "baseline+review": base_features + PRE_RACE_COLUMNS, "review_only": list(PRE_RACE_COLUMNS),
            "baseline+review_v2": base_features + ALL_COLUMNS,
            "baseline+review_v2_nogoing": base_features + PRODUCTION_COLUMNS_}
    summary_path = OUT_DIR / "summary.csv"
    results = {row["arm"]: row for row in pd.read_csv(summary_path).to_dict("records")} if summary_path.exists() else {}
    preds = {}
    for name in args.arms:
        path = PREDICTION_DIR / f"predictions_{name.replace('+', '_plus_')}.parquet"
        if path.exists() and not args.rerun:
            preds[name] = pd.read_parquet(path)
            if name in results:
                continue
        else:
            start = time.time()
            predictions, logs = monthly_walk_forward(frame, arms[name], months, CALIBRATION_MONTHS)
            predictions.to_parquet(path)
            preds[name] = predictions
        row = summarize(name, preds[name])
        row["n_features"] = len(arms[name])
        results[name] = row
        print(json.dumps(row, default=str, ensure_ascii=False), flush=True)
        pd.DataFrame(list(results.values())).to_csv(summary_path, index=False)
    pd.DataFrame(list(results.values())).to_csv(summary_path, index=False)
    diffs_path = OUT_DIR / "bootstrap_vs_baseline.json"
    diffs = json.loads(diffs_path.read_text(encoding="utf-8")) if diffs_path.exists() else {}
    if "baseline" not in preds and (PREDICTION_DIR / "predictions_baseline.parquet").exists():
        preds["baseline"] = pd.read_parquet(PREDICTION_DIR / "predictions_baseline.parquet")
    for name in args.arms:
        if name != "baseline" and name in preds and "baseline" in preds:
            diffs[name] = bootstrap_diff(preds["baseline"], preds[name])
    if "baseline+review" not in preds and (PREDICTION_DIR / "predictions_baseline_plus_review.parquet").exists():
        preds["baseline+review"] = pd.read_parquet(PREDICTION_DIR / "predictions_baseline_plus_review.parquet")
    for name in args.arms:
        if "review_v2" in name and name in preds and "baseline+review" in preds:
            diffs[f"{name} (vs baseline+review)"] = bootstrap_diff(preds["baseline+review"], preds[name])
    diffs_path.write_text(json.dumps(diffs, indent=2), encoding="utf-8")
    print(json.dumps(diffs, indent=2))


if __name__ == "__main__":
    main()
