"""基準モデルの再現性確認(必須)。

(1) 2021-09の1か月で、現行環境の再実行・スレッド数違いが完全一致するか、11/14保存の全クラス基準と一致するか、
    2勝以上の学習(モデルB)が11/20保存のモデルB予測と一致するか、を確認する。
(2) A/BのA0(モデルB再実行)の全期間予測を、11/20保存のモデルB予測と月別に比較する(2勝以上のレース)。
    出力: reports/inner_outer_ab/inner_outer_ab_repro.csv / inner_outer_ab_repro_monthly.csv
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import src.ranker_walk_forward_backtest as wf  # noqa: E402
from scripts import raceverse_v3_furlong_weight_retrain as retrain  # noqa: E402

OUT = ROOT / "reports" / "inner_outer_ab"
STORED_ALL = ROOT / "reports/raceverse_v3/data_integrity_20261114/retraining/retrained_predictions.parquet"
STORED_B = ROOT / "reports/raceverse_v3/exclude_class1_20261120/predictions.parquet"
REFERENCE = {"races": 4744, "hit_rate_pct": 28.836424957841484, "roi_pct": 85.11593591905566}


def _max_diff(a: pd.DataFrame, b: pd.DataFrame, suffix: str) -> float:
    merged = a.merge(b[["race_id", "horse_id", "ranker_score"]], on=["race_id", "horse_id"], suffixes=("", suffix))
    return float(np.abs(merged["ranker_score"] - merged[f"ranker_score{suffix}"]).max())


def main() -> None:
    _, frame, features, _, _ = retrain.build_eligible_frame("base")
    month = pd.Timestamp("2021-09-01")
    evaluation = frame[frame["date"].ge(month) & frame["date"].lt(month + pd.DateOffset(months=1))].copy()
    checks = []

    def run(training, label, threads=None):
        original = wf.LGBMRanker

        class Wrapped(original):
            def __init__(self, **kwargs):
                if threads:
                    kwargs["n_jobs"] = threads
                super().__init__(**kwargs)

        wf.LGBMRanker = Wrapped
        try:
            predictions, meta = wf.forecast_ranker(training, evaluation, features, month, wf.CALIBRATION_MONTHS, label)
        finally:
            wf.LGBMRanker = original
        return predictions, meta

    all_a, _ = run(frame, "all_a")
    all_b, _ = run(frame, "all_b")
    all_1, _ = run(frame, "all_1thread", threads=1)
    stored_all = pd.read_parquet(STORED_ALL)
    class2, meta = run(frame[~frame["class_label"].eq("class1")], "class2plus")
    stored_b = pd.read_parquet(STORED_B)
    checks += [
        {"check": "全クラス: 同一条件の再実行どうしの最大スコア差(2021-09)", "max_abs_score_diff": _max_diff(all_a, all_b, "_rerun")},
        {"check": "全クラス: 1スレッドと既定スレッドの最大スコア差", "max_abs_score_diff": _max_diff(all_a, all_1, "_1t")},
        {"check": "全クラス: 11/14保存の基準予測との最大スコア差", "max_abs_score_diff": _max_diff(all_a, stored_all, "_stored")},
        {"check": "2勝以上(モデルB): 現行再実行と11/20保存のモデルB予測の最大スコア差", "max_abs_score_diff": _max_diff(class2, stored_b, "_stored")},
        {"check": "2勝以上(モデルB): 学習レース数 現行 / 保存", "max_abs_score_diff": np.nan, "detail": f"{meta['train_races']} / 8327(保存ログ)"},
    ]
    feature_columns = [c for c in features if c in stored_b.columns]
    merged = evaluation.merge(stored_b[["race_id", "horse_id"] + feature_columns], on=["race_id", "horse_id"], suffixes=("", "_stored"))
    drift = 0
    for c in feature_columns:
        a = pd.to_numeric(merged[c], errors="coerce").to_numpy(float)
        b = pd.to_numeric(merged[f"{c}_stored"], errors="coerce").to_numpy(float)
        drift += int((np.nan_to_num(a, nan=-9e9) != np.nan_to_num(b, nan=-9e9)).any())
    checks.append({"check": "評価行(2021-09)の109特徴量のうち、11/20保存と値が異なる列数", "max_abs_score_diff": np.nan, "detail": str(drift)})
    pd.DataFrame(checks).to_csv(OUT / "inner_outer_ab_repro.csv", index=False, encoding="utf-8-sig")

    a0_path = OUT / "predictions" / "exploration" / "A0.parquet"
    if a0_path.exists():
        a0 = pd.read_parquet(a0_path)
        a0["date"] = pd.to_datetime(a0["date"])
        stored = stored_b[~stored_b["class_label"].eq("class1")][["race_id", "horse_id", "ranker_score", "date", "prediction_rank", "target", "win_payout"]]
        stored["date"] = pd.to_datetime(stored["date"])
        merged = a0.merge(stored, on=["race_id", "horse_id"], suffixes=("", "_stored"))
        merged["month"] = merged["date"].dt.strftime("%Y-%m")
        monthly = merged.groupby("month").apply(lambda d: pd.Series({
            "rows": len(d), "max_abs_score_diff": np.abs(d["ranker_score"] - d["ranker_score_stored"]).max(),
            "median_abs_score_diff": np.abs(d["ranker_score"] - d["ranker_score_stored"]).median(),
            "top1_same_horse_share": float(((d["prediction_rank"] == 1) == (d["prediction_rank_stored"] == 1))[d["prediction_rank"] == 1].mean())}))
        monthly.to_csv(OUT / "inner_outer_ab_repro_monthly.csv", encoding="utf-8-sig")
        top1_new = a0[a0["prediction_rank"] == 1]
        top1_old = stored[stored["prediction_rank"] == 1]
        summary = {
            "races_rerun": int(a0["race_id"].nunique()), "races_reference": REFERENCE["races"],
            "hit_rate_rerun_pct": float(top1_new["target"].mean() * 100), "hit_rate_reference_pct": REFERENCE["hit_rate_pct"],
            "roi_rerun_pct": float(top1_new["win_payout"].sum() / (len(top1_new) * 100) * 100), "roi_reference_pct": REFERENCE["roi_pct"],
            "hit_rate_stored_file_pct": float(top1_old["target"].mean() * 100),
            "roi_stored_file_pct": float(top1_old["win_payout"].sum() / (len(top1_old) * 100) * 100),
        }
        pd.Series(summary).to_csv(OUT / "inner_outer_ab_repro_summary.csv", header=["value"], encoding="utf-8-sig")
        print(summary)
    print(pd.DataFrame(checks).to_string(index=False))


if __name__ == "__main__":
    main()
