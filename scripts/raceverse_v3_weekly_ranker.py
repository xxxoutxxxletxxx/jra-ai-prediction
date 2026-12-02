"""122特徴Rankerを全期間で週次walk-forward再学習し、能力スコアを週ごとに0〜1へ正規化して保存する。

- 週は月曜始まり。各週は「その週の月曜より前」の結果だけで学習する。
- 評価前の履歴期間(2019年〜)と評価期間(2021-09〜2026-08)を同じ特徴量・同じ手順で作る。
- 正規化: 各週のモデルが出力したraw scoreを、その週に採点した全馬のmin-maxで0〜1へ線形変換する。
  使うのは特徴量から出る予測値だけで、結果(着順・払戻)は使わない。レース内の順位は変わらない。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from raceverse.periods import period_range
from scripts import raceverse_v3_furlong_weight_retrain as retrain
from src.ranker_walk_forward_backtest import ranker_scores

FEATURE_SET = "furlong_no_legacy_pace"
HISTORY_START = pd.Timestamp("2019-01-01")
EVAL_START = pd.Timestamp("2021-09-01")
END = pd.Timestamp("2026-09-01")
EXPECTED_EVAL_RACES = 9391
ABILITY_COLUMNS = ["race_id", "horse_id", "ability_score", "score_available_at", "model_training_cutoff"]


def minmax_01(scores: np.ndarray) -> tuple[np.ndarray, float, float]:
    lo, hi = float(np.min(scores)), float(np.max(scores))
    if hi <= lo:
        return np.full(len(scores), 0.5), lo, hi
    return (scores - lo) / (hi - lo), lo, hi


def score_week(frame: pd.DataFrame, week: pd.Timestamp, features: list[str]):
    evaluation = frame[frame["date"].ge(week) & frame["date"].lt(week + pd.Timedelta(days=7))]
    if evaluation.empty:
        return None
    train = frame[frame["date"] < week]
    raw = ranker_scores(train, evaluation, features)
    scaled, lo, hi = minmax_01(raw)
    table = pd.DataFrame({
        "race_id": evaluation["race_id"].astype(str).to_numpy(),
        "horse_id": evaluation["horse_id"].astype(str).to_numpy(),
        "ability_score": scaled,
        "score_available_at": evaluation["date"].to_numpy(),
        "model_training_cutoff": week - pd.Timedelta(days=1),
        "ranker_score_raw": raw,
        "week_start": week,
    })
    log = {
        "week_start": week.strftime("%Y-%m-%d"),
        "train_end": (week - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        "train_races": int(train["race_id"].nunique()),
        "evaluation_races": int(evaluation["race_id"].nunique()),
        "evaluation_horses": int(len(evaluation)),
        "raw_min": lo,
        "raw_max": hi,
    }
    return table, log


def validate(table: pd.DataFrame, eligible: pd.DataFrame) -> None:
    if table.duplicated(["race_id", "horse_id"]).any():
        raise RuntimeError("race_id・horse_idの重複があります")
    if not np.isfinite(table["ability_score"]).all() or not table["ability_score"].between(0, 1).all():
        raise RuntimeError("能力スコアが0〜1の有限値ではありません")
    if not (pd.to_datetime(table["model_training_cutoff"]) < pd.to_datetime(table["score_available_at"])).all():
        raise RuntimeError("学習終了日が予測日より前でない行があります")
    if (pd.to_datetime(table["week_start"]) > pd.to_datetime(table["score_available_at"])).any():
        raise RuntimeError("週の開始日より前の日付が混在しています")
    expected = set(eligible.loc[eligible["date"].ge(EVAL_START) & eligible["date"].lt(END), "race_id"].astype(str))
    actual = set(table.loc[pd.to_datetime(table["score_available_at"]).ge(EVAL_START), "race_id"])
    if len(expected) != EXPECTED_EVAL_RACES or actual != expected:
        raise RuntimeError(f"評価期間のレース集合が不一致です: expected={len(expected)}, actual={len(actual)}")


def run(out_dir: Path, max_weeks: int | None = None) -> None:
    started = time.time()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"出力先が空ではありません。既存ファイルを保護するため中止します: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    eligible, frame, features, _, _ = retrain.build_eligible_frame(FEATURE_SET)
    frame = frame[frame["date"] < END]

    parts, logs = [], []
    weeks = period_range(HISTORY_START, END, "week")
    if max_weeks:
        weeks = weeks[-max_weeks:]
    for week in weeks:
        result = score_week(frame, week, features)
        if result is None:
            continue
        parts.append(result[0])
        logs.append(result[1])
        print(f"{week:%Y-%m-%d}: train={logs[-1]['train_races']} eval={logs[-1]['evaluation_races']}", flush=True)
    table = pd.concat(parts, ignore_index=True)
    if not max_weeks:
        validate(table, eligible)
    table_path = out_dir / "ability_weekly_122_scaled01.parquet"
    table.to_parquet(table_path, index=False)
    pd.DataFrame(logs).to_csv(out_dir / "weekly_training_log.csv", index=False)
    digest = hashlib.sha256(table_path.read_bytes()).hexdigest()
    manifest = {
        "experiment": "122-feature Ranker, weekly expanding-window walk-forward over the whole history",
        "feature_set": FEATURE_SET,
        "feature_count": len(features),
        "features": features,
        "history_start": str(HISTORY_START.date()),
        "evaluation_window": [str(EVAL_START.date()), str(END.date())],
        "weeks": len(logs),
        "rows": len(table),
        "races": int(table["race_id"].nunique()),
        "scaling": "per-week min-max of raw ranker score over all horses scored that week (0..1, linear)",
        "ranker": {"model": "LGBMRanker lambdarank, 180 trees, random_state=42", "calibration": "not applied (raw score only)"},
        "ability_table_sha256": digest,
        "runtime_sec": time.time() - started,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Completed {len(logs)} weeks, {len(table)} rows: {table_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="122特徴Rankerを全期間で週次再学習し0〜1に正規化する")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/raceverse/weekly_ranker_122_scaled01")
    parser.add_argument("--max-weeks", type=int, default=None, help="動作確認用: 末尾のN週だけ実行(検証は省略)")
    args = parser.parse_args()
    run(args.out, args.max_weeks)


if __name__ == "__main__":
    main()
