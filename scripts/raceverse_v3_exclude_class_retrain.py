"""指定クラスのレースを学習・校正から外してRankerを月次walk-forward再学習し、現行の再学習結果と比較する。

評価は全適格レースに対して行う(除外クラスのレースも予測は出すが、学習・温度校正には使わない)。
比較は同じレース集合・同じ109特徴量・同じ月次設定の現行結果(retrained_predictions.parquet)との差分。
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

from scripts import raceverse_v3_furlong_weight_retrain as retrain
from src.ranker_walk_forward_backtest import CALIBRATION_MONTHS, forecast_ranker, month_starts

BASELINE = ROOT / "reports/raceverse_v3/data_integrity_20261114/retraining/retrained_predictions.parquet"
BASELINE_LOG = ROOT / "reports/raceverse_v3/data_integrity_20261114/retraining/monthly_training_log.csv"
DEFAULT_OUT = ROOT / "reports/raceverse_v3/exclude_class1_20261120"
START, END = retrain.START, retrain.END


def top1_stats(rows: pd.DataFrame) -> dict:
    top = rows[rows["prediction_rank"].eq(1)]
    bets = len(top)
    return {
        "bets": bets,
        "hits": int(top["target"].sum()),
        "hit_rate_pct": float(top["target"].mean() * 100) if bets else float("nan"),
        "roi_pct": float(top["win_payout"].sum() / (bets * 100) * 100) if bets else float("nan"),
        "payout": float(top["win_payout"].sum()),
    }


def run(out_dir: Path, exclude: str) -> None:
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    eligible, frame, features, _, _ = retrain.build_eligible_frame("base")
    if exclude == "none":
        train_frame = frame
    else:
        if frame["class_label"].eq(exclude).sum() == 0:
            raise ValueError(f"除外クラスが存在しません: {exclude}")
        train_frame = frame[~frame["class_label"].eq(exclude)]

    parts, logs = [], []
    for month in month_starts(START, END):
        evaluation = frame[frame["date"].ge(month) & frame["date"].lt(month + pd.DateOffset(months=1))].copy()
        if evaluation.empty:
            continue
        predictions, metadata = forecast_ranker(
            train_frame, evaluation, features, month, CALIBRATION_MONTHS, f"monthly_wf_exclude_{exclude}"
        )
        parts.append(predictions)
        logs.append({
            "prediction_month": month.strftime("%Y-%m"),
            "train_races": metadata["train_races"],
            "calibration_races": metadata["calibration_races"],
            "temperature": metadata["temperature"],
            "evaluation_races": evaluation["race_id"].nunique(),
        })
        print(f"{month:%Y-%m}: train={metadata['train_races']} eval={evaluation['race_id'].nunique()}", flush=True)

    predictions = pd.concat(parts, ignore_index=True)
    if predictions["race_id"].nunique() != retrain.EXPECTED_RACES:
        raise RuntimeError("評価レース数が想定と違います")
    if not (pd.to_datetime(predictions["model_train_end_date"]) < pd.to_datetime(predictions["date"])).all():
        raise RuntimeError("学習終了日が予測日より前でない行があります")
    predictions.to_parquet(out_dir / "predictions.parquet", index=False)
    pd.DataFrame(logs).to_csv(out_dir / "monthly_training_log.csv", index=False)

    base = pd.read_parquet(BASELINE)
    rows = []
    for label, mask_fn in (
        ("全レース", lambda d: np.ones(len(d), dtype=bool)),
        (f"{exclude}を除く", lambda d: ~d["class_label"].eq(exclude)),
        (f"{exclude}のみ", lambda d: d["class_label"].eq(exclude)),
    ):
        for name, data in (("現行(全クラス学習)", base), (f"{exclude}除外学習", predictions)):
            rows.append({"subset": label, "model": name, **top1_stats(data[mask_fn(data)])})
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "comparison.csv", index=False)

    year = pd.to_datetime(predictions["date"]).dt.year
    base_year = pd.to_datetime(base["date"]).dt.year
    yearly = []
    for y in sorted(year.unique()):
        for name, data, years in (("現行", base, base_year), (f"{exclude}除外学習", predictions, year)):
            sub = data[years.eq(y) & ~data["class_label"].eq(exclude)]
            yearly.append({"year": int(y), "model": name, **top1_stats(sub)})
    pd.DataFrame(yearly).to_csv(out_dir / "comparison_by_year_non_excluded.csv", index=False)

    # 乱数・並び順の影響を見るため、最初の月を同条件(全クラス学習)で再実行して現行結果と一致するか確認する
    first = month_starts(START, END)[0]
    evaluation = frame[frame["date"].ge(first) & frame["date"].lt(first + pd.DateOffset(months=1))].copy()
    control, _ = forecast_ranker(frame, evaluation, features, first, CALIBRATION_MONTHS, "control")
    merged = control.merge(base[["race_id", "horse_id", "ranker_score"]], on=["race_id", "horse_id"], suffixes=("", "_base"))
    control_diff = float((merged["ranker_score"] - merged["ranker_score_base"]).abs().max())

    meta = {"exclude": exclude, "features": len(features), "control_max_abs_score_diff_2021_09": control_diff,
            "runtime_sec": time.time() - started}
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(json.dumps(meta, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--exclude", default="class1", help="学習・校正から除外する class_label。noneで除外なしの対照実行")
    args = parser.parse_args()
    run(args.out, args.exclude)


if __name__ == "__main__":
    main()
