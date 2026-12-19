#!/usr/bin/env python3
"""Evaluate production Model B with weekly, leakage-safe five-year walk-forward."""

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

from raceverse.review.adapters import ReviewData, load_review_data
from raceverse.review.classes import PREDICTION_CLASSES
from raceverse.review.features import PRODUCTION_COLUMNS, pre_race_features_from_outputs
from raceverse.review.live_features import DEFAULT_FIRST_FIGURE_MONTH
from raceverse.review.pipeline import build_review
from raceverse.v3.live import (
    EXTERNAL_COLUMNS,
    GOING_COLUMNS,
    attach_v3_features,
    build_live_v3_features,
)
from src import ranker_walk_forward_backtest as wf
from src.backtest import build_v1_features, integer, race_id, text, valid_result, load_data
from src.ranker_production_predict import (
    DB_PATH,
    HISTORY_START_YEAR,
    JRA_CODES,
    MODEL_B_MODE,
    _class_label_for_race,
    _race_first_prize,
    _validate_features,
    model_b_features,
)

START = pd.Timestamp("2021-09-01")
END = pd.Timestamp("2026-09-01")
DEFAULT_OUT = ROOT / "reports" / "ranker_model_b_5y_202109_202609"
OLD_WEEKLY_SCORES = ROOT / "reports" / "raceverse" / "weekly_ranker_116_scaled01" / "ability_weekly_116_scaled01.parquet"
PLACE_PAYOUT_COLUMNS = [
    f"PayFukusyo{index}{suffix}"
    for index in range(5)
    for suffix in ("Umaban", "Pay")
]


def place_payout_map() -> dict[tuple[str, int], float]:
    import sqlite3

    key_columns = ["idYear", "idMonthDay", "idJyoCD", "idKaiji", "idNichiji", "idRaceNum"]
    query = (
        f"SELECT {', '.join(key_columns + PLACE_PAYOUT_COLUMNS)} "
        "FROM NL_HR_PAY WHERE idYear >= '2012'"
    )
    values: dict[tuple[str, int], float] = {}
    with sqlite3.connect(DB_PATH) as connection:
        for record in connection.execute(query):
            row = dict(zip(key_columns + PLACE_PAYOUT_COLUMNS, record))
            race = "-".join(str(row[column]).strip() for column in key_columns)
            for index in range(5):
                try:
                    number = int(float(row[f"PayFukusyo{index}Umaban"] or 0))
                    payout = float(row[f"PayFukusyo{index}Pay"] or 0)
                except (TypeError, ValueError):
                    continue
                if number:
                    values[(race, number)] = payout
    return values


def is_recoverable_nonfinisher(row: dict) -> bool:
    return (
        text(row.get("headDataKubun")) == "7"
        and integer(row.get("KakuteiJyuni")) == 0
        and text(row.get("IJyoCD")) == "4"
    )


def historical_base_frame(end: pd.Timestamp, include_nonfinishers: bool = False) -> pd.DataFrame:
    data, _, _ = load_data(DB_PATH, min_year=HISTORY_START_YEAR)
    data = [
        row
        for row in data
        if str(row.get("idJyoCD", "")).zfill(2) in JRA_CODES
        and row["date"] < end.date()
        and (valid_result(row) or (include_nonfinishers and is_recoverable_nonfinisher(row)))
    ]
    rows = build_v1_features(data, include_unfinished=include_nonfinishers)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("Historical Ranker feature frame is empty")
    frame["date"] = pd.to_datetime(frame["date"])
    frame["race_id"] = frame["race_id"].astype(str)
    frame["horse_id"] = frame["horse_id"].astype(str)
    class_by_race = {race_id(row): _class_label_for_race(row) for row in data}
    frame["race_class_label"] = frame["race_id"].map(class_by_race)
    actual_rank = pd.to_numeric(frame["actual_rank"], errors="coerce")
    eligible_rank = actual_rank.gt(0)
    if include_nonfinishers:
        eligible_rank |= actual_rank.eq(0) & frame["IJyoCD"].astype(str).eq("4")
    frame = frame[
        frame["idJyoCD"].astype(str).str.zfill(2).isin(JRA_CODES)
        & ~frame["surface"].astype(str).str.contains("障", na=False)
        & frame["race_class_label"].isin(PREDICTION_CLASSES)
        & (frame.apply(_race_first_prize, axis=1) > 8_000_000)
        & eligible_rank
        & (pd.to_numeric(frame["odds"], errors="coerce") > 0)
        & (frame["headDataKubun"].astype(str) == "7")
    ].copy()
    if frame.duplicated(["race_id", "horse_id"]).any():
        raise RuntimeError("Historical base rows contain duplicate race_id/horse_id pairs")
    return frame.reset_index(drop=True)


def historical_review_outputs(end: pd.Timestamp, include_nonfinishers: bool = False):
    data = load_review_data(DB_PATH, min_year=2015, include_started_nonfinishers=include_nonfinishers)
    dates = pd.to_datetime(data.races["date"])
    keep = (dates < end).to_numpy()
    races = data.races.loc[keep].copy()
    race_ids = set(races["race_id"].astype(str))
    runs = data.runs[data.runs["race_id"].astype(str).isin(race_ids)].copy()
    corners = data.corner_strings[data.corner_strings["race_id"].astype(str).isin(race_ids)].copy()
    clipped = ReviewData(races, runs, data.laps[keep], corners, data.warnings)
    return build_review(clipped, DEFAULT_FIRST_FIGURE_MONTH)


def attach_production_features(
    frame: pd.DataFrame,
    outputs,
    prediction_start: pd.Timestamp,
    extra_v3_columns: list[str] | None = None,
) -> pd.DataFrame:
    from raceverse.v3.external import (
        LOCAL_GRADE_SHADOW_COLUMNS,
        NON_JRA_DIRT_GRADE_SHADOW_COLUMNS,
    )

    review = pre_race_features_from_outputs(outputs, list(PRODUCTION_COLUMNS))
    review["race_id"] = review["race_id"].astype(str)
    review["horse_id"] = review["horse_id"].astype(str)
    empty = frame.iloc[:0].copy()
    frame, _, _ = wf_attach_review(frame, empty, review)

    extra_columns = set(extra_v3_columns or ())
    v3 = build_live_v3_features(
        outputs,
        prediction_start,
        DB_PATH,
        include_local_grade_shadow=bool(extra_columns.intersection(LOCAL_GRADE_SHADOW_COLUMNS)),
        include_non_jra_dirt_grade_shadow=bool(
            extra_columns.intersection(NON_JRA_DIRT_GRADE_SHADOW_COLUMNS)
        ),
    )
    v3["race_id"] = v3["race_id"].astype(str)
    v3["horse_id"] = v3["horse_id"].astype(str)
    frame, _, _ = attach_v3_features(
        frame,
        frame.iloc[:0].copy(),
        v3,
        None,
        list(GOING_COLUMNS) + list(EXTERNAL_COLUMNS) + list(extra_v3_columns or ()),
    )
    return frame


def wf_attach_review(frame: pd.DataFrame, empty: pd.DataFrame, review: pd.DataFrame):
    from raceverse.review.live_features import attach_review_features

    return attach_review_features(frame, empty, review, list(PRODUCTION_COLUMNS))


def score_weekly(frame: pd.DataFrame, features: list[str], start: pd.Timestamp, end: pd.Timestamp):
    first_week = start - pd.Timedelta(days=start.weekday())
    weeks = pd.date_range(first_week, end, freq="W-MON")
    predictions, logs = [], []
    for week in weeks:
        evaluation = frame[
            frame["date"].ge(max(week, start))
            & frame["date"].lt(min(week + pd.Timedelta(days=7), end))
        ].copy()
        if evaluation.empty:
            continue
        scored, metadata = wf.forecast_ranker(
            frame,
            evaluation,
            features,
            week,
            wf.CALIBRATION_MONTHS,
            MODEL_B_MODE,
        )
        predictions.append(scored)
        logs.append({
            "week_start": week.strftime("%Y-%m-%d"),
            "train_end": metadata["train_end"].strftime("%Y-%m-%d"),
            "train_races": metadata["train_races"],
            "calibration_start": metadata["calibration_start"].strftime("%Y-%m-%d")
            if metadata["calibration_start"] is not None else "",
            "calibration_end": metadata["calibration_end"].strftime("%Y-%m-%d")
            if metadata["calibration_end"] is not None else "",
            "calibration_races": metadata["calibration_races"],
            "temperature": metadata["temperature"],
            "evaluation_races": evaluation["race_id"].nunique(),
        })
        print(
            f"{week:%Y-%m-%d}: train={metadata['train_races']} "
            f"calibration={metadata['calibration_races']} "
            f"evaluation={evaluation['race_id'].nunique()}",
            flush=True,
        )
    if not predictions:
        raise RuntimeError("No weekly predictions were produced")
    result = pd.concat(predictions, ignore_index=True)
    if result.duplicated(["race_id", "horse_id"]).any():
        raise RuntimeError("Walk-forward predictions contain duplicate race_id/horse_id pairs")
    if not (pd.to_datetime(result["model_train_end_date"]) < pd.to_datetime(result["date"])).all():
        raise RuntimeError("At least one prediction used a model trained on or after its race date")
    probability_sums = result.groupby("race_id")["ranker_win_probability"].sum()
    if not np.allclose(probability_sums.to_numpy(), 1.0, atol=1e-8):
        raise RuntimeError("Predicted win probabilities do not sum to one within each race")
    return result, logs


def top1_roi(rows: pd.DataFrame) -> dict:
    top = rows[rows["prediction_rank"].eq(1)].copy()
    investment = len(top) * 100
    if not investment:
        raise RuntimeError("No Top1 bets are available")
    return {
        "races": int(len(top)),
        "win_hits": int(top["win_payout"].gt(0).sum()),
        "win_hit_rate_pct": float(top["win_payout"].gt(0).mean() * 100),
        "win_investment_yen": investment,
        "win_return_yen": float(top["win_payout"].sum()),
        "win_roi_pct": float(top["win_payout"].sum() / investment * 100),
        "place_hits": int(top["place_payout"].gt(0).sum()),
        "place_hit_rate_pct": float(top["place_payout"].gt(0).mean() * 100),
        "place_investment_yen": investment,
        "place_return_yen": float(top["place_payout"].sum()),
        "place_roi_pct": float(top["place_payout"].sum() / investment * 100),
    }


def old_model_comparison(predictions: pd.DataFrame, current_top: pd.DataFrame) -> dict:
    old = pd.read_parquet(OLD_WEEKLY_SCORES, columns=[
        "race_id", "horse_id", "ability_score", "score_available_at",
    ])
    old["race_id"] = old["race_id"].astype(str)
    old["horse_id"] = old["horse_id"].astype(str)
    old["score_available_at"] = pd.to_datetime(old["score_available_at"])
    old = old[old["score_available_at"].ge(START) & old["score_available_at"].lt(END)]
    old = old.merge(
        predictions[["race_id", "horse_id", "date", "umaban", "win_payout", "place_payout"]],
        on=["race_id", "horse_id"],
        how="inner",
        validate="one_to_one",
    )
    old_top = old.sort_values(
        ["race_id", "ability_score", "horse_id"],
        ascending=[True, False, True],
        kind="stable",
    ).drop_duplicates("race_id")
    common = set(old_top["race_id"]) & set(current_top["race_id"])
    if not common:
        raise RuntimeError("No common races with the saved 116-feature Ranker")
    old_top["prediction_rank"] = 1
    old_stats = top1_roi(old_top[old_top["race_id"].isin(common)])
    current_stats = top1_roi(current_top[current_top["race_id"].isin(common)])
    return {
        "common_races": len(common),
        "saved_116_feature_ranker": old_stats,
        "production_model_b_115_features": current_stats,
    }


def run(start: pd.Timestamp, end: pd.Timestamp, output: Path, reuse_predictions: bool = False) -> None:
    if end <= start:
        raise ValueError("--end must be later than --start")
    predictions_path = output / "walk_forward_predictions.parquet"
    if output.exists() and any(output.iterdir()) and not reuse_predictions:
        raise FileExistsError(f"Output directory is not empty: {output}")
    if reuse_predictions and not predictions_path.exists():
        raise FileNotFoundError(f"Prediction cache not found: {predictions_path}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    if reuse_predictions:
        print(f"Reusing saved predictions from {predictions_path}", flush=True)
        predictions = pd.read_parquet(predictions_path)
        log_path = output / "weekly_training_log.csv"
        logs = pd.read_csv(log_path).to_dict("records") if log_path.exists() else []
        if not logs:
            raise RuntimeError(f"Weekly training log is missing or empty: {log_path}")
        expected_races = int(sum(int(row["evaluation_races"]) for row in logs))
        features = model_b_features()
    else:
        print("Building point-in-time Ranker features", flush=True)
        frame = historical_base_frame(end)
        outputs = historical_review_outputs(end)
        frame = attach_production_features(frame, outputs, start)
        features = model_b_features()
        if len(features) != 115:
            raise RuntimeError(f"Expected 115 production Model B features, got {len(features)}")
        _validate_features(frame, frame.iloc[:0].copy(), features)

        win_payouts = wf.payout_map()
        place_payouts = place_payout_map()
        umaban_column = "umaban" if "umaban" in frame else "Umaban"
        frame["umaban"] = pd.to_numeric(frame[umaban_column], errors="coerce")
        frame["win_payout"] = [
            win_payouts.get((race, int(number)), 0.0) if pd.notna(number) else 0.0
            for race, number in zip(frame["race_id"], frame["umaban"])
        ]
        frame["place_payout"] = [
            place_payouts.get((race, int(number)), 0.0) if pd.notna(number) else 0.0
            for race, number in zip(frame["race_id"], frame["umaban"])
        ]
        frame = frame.sort_values(["date", "race_id", "horse_id"], kind="stable").reset_index(drop=True)
        expected_races = frame.loc[
            frame["date"].ge(start) & frame["date"].lt(end), "race_id"
        ].nunique()

        print(f"Scoring {start.date()} through {(end - pd.Timedelta(days=1)).date()}", flush=True)
        predictions, logs = score_weekly(frame, features, start, end)
        prediction_columns = [
            "date", "race_id", "horse_id", "horse_name", "actual_rank", "umaban",
            "win_payout", "place_payout", "ranker_score", "ranker_win_probability",
            "prediction_rank", "model_train_end_date", "evaluation_mode",
        ]
        predictions[prediction_columns].to_parquet(predictions_path, index=False)
        pd.DataFrame(logs).to_csv(output / "weekly_training_log.csv", index=False)

    actual_races = predictions["race_id"].nunique()
    if actual_races != expected_races:
        raise RuntimeError(f"Evaluation race coverage mismatch: expected={expected_races}, actual={actual_races}")

    current_top = predictions[predictions["prediction_rank"].eq(1)].copy()
    current_stats = top1_roi(current_top)
    comparison = old_model_comparison(predictions, current_top)
    monthly = []
    current_top["month"] = pd.to_datetime(current_top["date"]).dt.strftime("%Y-%m")
    for month, group in current_top.groupby("month", sort=True):
        monthly.append({"month": month, **top1_roi(group)})

    top_columns = [
        "date", "race_id", "horse_id", "horse_name", "actual_rank", "umaban",
        "ranker_score", "ranker_win_probability", "win_payout", "place_payout",
        "model_train_end_date", "evaluation_mode",
    ]
    current_top[top_columns].to_csv(output / "top1_predictions.csv", index=False)
    pd.DataFrame(monthly).to_csv(output / "monthly_results.csv", index=False)
    (output / "metrics.json").write_text(json.dumps({
        "evaluation_start": start.date().isoformat(),
        "evaluation_end_exclusive": end.date().isoformat(),
        "feature_count": len(features),
        "features": features,
        "eligible_races": expected_races,
        "weekly_folds": len(logs),
        "current_model_b": current_stats,
        "same_race_set_comparison": comparison,
        "runtime_seconds": time.time() - started,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = [
        "# Production Model B: five-year Top1 return",
        "",
        f"- Evaluation period: {start.date()} to {(end - pd.Timedelta(days=1)).date()}",
        f"- Eligible races: {expected_races:,}; features: {len(features)}",
        f"- Training cadence: weekly expanding-window Walk-Forward; each week uses only earlier race results.",
        f"- Calibration: preceding {wf.CALIBRATION_MONTHS} months; same `forecast_ranker` and international-prior code as production.",
        "- Scope: JRA flat races in class 2, class 3, open, listed, G1, G2, or G3; first prize > 8,000,000 yen.",
        "- Stakes: one 100-yen win bet and one separate 100-yen place bet on each race's rank 1.",
        "- Payouts: official settled payout records; this is a historical reference, not a pre-race-odds simulation.",
        "",
        "## Production Model B",
        f"- Win: {current_stats['win_roi_pct']:.2f}% ({current_stats['win_return_yen']:,.0f} / {current_stats['win_investment_yen']:,.0f} yen; {current_stats['win_hits']:,} hits).",
        f"- Place: {current_stats['place_roi_pct']:.2f}% ({current_stats['place_return_yen']:,.0f} / {current_stats['place_investment_yen']:,.0f} yen; {current_stats['place_hits']:,} hits).",
        "",
        "## Comparison on the same races",
        f"- Common races: {comparison['common_races']:,}.",
    ]
    for label, stats in (
        ("Saved 116-feature weekly Ranker", comparison["saved_116_feature_ranker"]),
        ("Production Model B, 115 features", comparison["production_model_b_115_features"]),
    ):
        summary.extend([
            f"- {label}: win {stats['win_roi_pct']:.2f}%, place {stats['place_roi_pct']:.2f}%.",
        ])
    (output / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "eligible_races": expected_races,
        "current_model_b": current_stats,
        "same_race_set_comparison": comparison,
        "runtime_seconds": time.time() - started,
    }, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=pd.Timestamp, default=START)
    parser.add_argument("--end", type=pd.Timestamp, default=END, help="Exclusive end date")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--reuse-predictions", action="store_true", help="Reuse saved weekly predictions; skip feature building and model fitting")
    args = parser.parse_args()
    run(args.start, args.end, args.out, args.reuse_predictions)


if __name__ == "__main__":
    main()
