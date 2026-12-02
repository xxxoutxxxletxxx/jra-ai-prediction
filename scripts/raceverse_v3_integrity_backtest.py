from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from raceverse.review.features import PRODUCTION_COLUMNS
from scripts import raceverse_v3_ablation as v3_ablation
from src.backtest import RANKER_MARGIN_CORRECTION_FEATURES
from src.ranker_walk_forward_backtest import (
    CALIBRATION_MONTHS,
    CACHE,
    TEST_END,
    forecast_ranker,
    month_starts,
    payout_map,
)

OUTPUT = ROOT / "reports" / "raceverse_v3" / "data_integrity_20261114" / "retraining"
BASELINE = ROOT / "data" / "cache" / "raceverse_v3" / "ablation" / "predictions_selected74_no_race_prize1.parquet"
START = pd.Timestamp("2021-09-01")
END = pd.Timestamp("2026-09-01")
RACE_KEY = ["idYear", "idMonthDay", "idJyoCD", "idKaiji", "idNichiji", "idRaceNum"]
CLASS_MAP = {
    "701": "newcomer",
    "703": "maiden",
    "005": "class1",
    "010": "class2",
    "016": "class3",
    "999": "open",
}
GRADE_MAP = {"A": "g1", "B": "g2", "C": "g3", "L": "listed", "D": "listed"}
TARGET_CLASSES = {"class1", "class2", "class3", "open", "listed", "g1", "g2", "g3"}
EXCLUDED_FEATURES = {
    "last3_race_first_prize",
    "rv_base_ability_w55",
    "rv_last1_abs_fig_w55",
    "rv_last1_weight_adj",
    "rv_mean3_abs_fig_w55",
    "rv_weight_adj_today",
}
COURSES = {
    "01": "札幌",
    "02": "函館",
    "03": "福島",
    "04": "新潟",
    "05": "東京",
    "06": "中山",
    "07": "中京",
    "08": "京都",
    "09": "阪神",
    "10": "小倉",
}


def _class_label(row: pd.Series) -> str:
    grade = str(row.get("GradeCD", "") or "").strip().upper()
    if grade in GRADE_MAP:
        return GRADE_MAP[grade]
    for index in (4, 3, 2, 1, 0):
        code = str(row.get(f"JyokenInfoJyokenCD{index}", "") or "").strip()
        if code and code != "000":
            return CLASS_MAP.get(code, "unknown")
    return "unknown"


def _is_eligible_target(status: object, surface: str, class_label: str) -> bool:
    return (
        str(status) == "7"
        and surface in {"turf", "dirt"}
        and class_label in TARGET_CLASSES
    )


def load_race_cohort() -> pd.DataFrame:
    columns = RACE_KEY + [
        "headDataKubun",
        "GradeCD",
        "TrackCD",
        *[f"JyokenInfoJyokenCD{index}" for index in range(5)],
    ]
    query = (
        f"SELECT {', '.join(columns)} FROM NL_RA_RACE "
        "WHERE idYear BETWEEN '2012' AND '2026' "
        "AND idJyoCD BETWEEN '01' AND '10'"
    )
    with sqlite3.connect(f"file:{ROOT / 'data/raw/race.db'}?mode=ro", uri=True) as connection:
        races = pd.read_sql_query(query, connection)
    races["date"] = pd.to_datetime(
        races["idYear"] + races["idMonthDay"], format="%Y%m%d", errors="coerce"
    )
    races = races[races["date"] < END].copy()
    races["race_id"] = races[RACE_KEY].astype(str).agg("-".join, axis=1)
    races["class_label"] = races.apply(_class_label, axis=1)
    track = pd.to_numeric(races["TrackCD"], errors="coerce")
    races["surface"] = np.select(
        [track.between(10, 22), track.between(23, 29), track.between(51, 59)],
        ["turf", "dirt", "jump"],
        default="unknown",
    )
    races["idJyoCD"] = races["idJyoCD"].astype(str).str.zfill(2)
    races["eligible"] = [
        _is_eligible_target(status, surface, class_label)
        for status, surface, class_label in zip(
            races["headDataKubun"], races["surface"], races["class_label"]
        )
    ]
    return races[
        ["race_id", "date", "idJyoCD", "class_label", "surface", "eligible"]
    ]


def load_filtered_frame(race_ids: set[str], feature_columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    identifiers = [
        "race_id",
        "date",
        "horse_id",
        "horse_name",
        "actual_rank",
        "target",
        "odds",
        "popularity",
        "umaban",
        "race_first_prize",
        "headDataKubun",
    ]
    available = set(pd.read_parquet(CACHE).columns)
    requested = list(dict.fromkeys(identifiers + feature_columns))
    missing = [column for column in requested if column not in available]
    if missing:
        raise RuntimeError(f"Feature cache is missing required columns: {missing}")
    frame = pd.read_parquet(CACHE, columns=requested)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["race_id"] = frame["race_id"].astype(str)
    frame = frame[
        frame["race_id"].isin(race_ids)
        & frame["date"].lt(END)
        & frame["actual_rank"].gt(0)
        & pd.to_numeric(frame["odds"], errors="coerce").gt(0)
        & frame["headDataKubun"].astype(str).eq("7")
    ].copy()
    payouts = payout_map()
    frame["win_payout"] = [
        payouts.get((race_id, int(umaban)), 0.0)
        for race_id, umaban in zip(frame["race_id"], frame["umaban"])
    ]
    frame.sort_values(["date", "race_id", "horse_id"], inplace=True)
    return frame.reset_index(drop=True), feature_columns


def _metrics(rows: pd.DataFrame) -> dict[str, float | int]:
    races = int(rows["race_id"].nunique())
    top = rows[rows["prediction_rank"].eq(1)]
    winners = rows[rows["target"].eq(1)]
    probability = rows["ranker_win_probability"].to_numpy(dtype=float)
    target = rows["target"].to_numpy(dtype=int)
    bin_edges = np.linspace(0.0, 1.0, 11)
    bin_index = np.minimum(np.digitize(probability, bin_edges[1:-1]), 9)
    calibration_error = 0.0
    for index in range(10):
        mask = bin_index == index
        if mask.any():
            calibration_error += float(mask.mean()) * abs(
                float(probability[mask].mean()) - float(target[mask].mean())
            )
    return {
        "races": races,
        "runner_rows": len(rows),
        "top1_hits": int(top["target"].sum()),
        "top1_hit_rate_pct": float(top["target"].mean() * 100) if len(top) else 0.0,
        "top1_bets": len(top),
        "top1_payout_yen": float(top["win_payout"].sum()),
        "top1_roi_pct": (
            float(top["win_payout"].sum() / (len(top) * 100) * 100) if len(top) else 0.0
        ),
        "winner_logloss": (
            float(-np.log(np.clip(winners["ranker_win_probability"], 1e-12, 1.0)).mean())
            if len(winners)
            else float("nan")
        ),
        "runner_brier": float(brier_score_loss(target, probability)),
        "runner_logloss": float(log_loss(target, np.clip(probability, 1e-6, 1 - 1e-6))),
        "auc": float(roc_auc_score(target, probability)) if len(np.unique(target)) > 1 else float("nan"),
        "mean_top1_probability": float(top["ranker_win_probability"].mean()) if len(top) else 0.0,
        "ece_10_bins": calibration_error,
    }


def _stratified_metrics(rows: pd.DataFrame, model_name: str) -> list[dict]:
    groups = [
        ("year", rows["date"].dt.year.astype(str)),
        ("racecourse", rows["racecourse"]),
        ("surface", rows["surface"]),
        ("class", rows["class_label"]),
    ]
    output = []
    for dimension, labels in groups:
        for label in sorted(labels.dropna().unique()):
            subset = rows.loc[labels.eq(label)]
            output.append(
                {
                    "model": model_name,
                    "dimension": dimension,
                    "value": label,
                    **_metrics(subset),
                }
            )
    return output


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cohort = load_race_cohort()
    eligible = cohort[cohort["eligible"]].copy()
    eligible_ids = set(eligible["race_id"])
    base_features = list(RANKER_MARGIN_CORRECTION_FEATURES)
    v3_ablation.load_frame = lambda columns: load_filtered_frame(eligible_ids, columns)
    frame, loaded_base_features = v3_ablation.build_frame(base_features)
    features = [
        feature
        for feature in v3_ablation.arm_features(loaded_base_features)["CX"]
        if feature not in EXCLUDED_FEATURES
    ]
    if len(features) != 115 or len(set(features)) != 115:
        raise RuntimeError(f"Expected 115 unique Ranker features, got {len(features)}")
    missing_features = [feature for feature in features if feature not in frame]
    if missing_features:
        raise RuntimeError(f"Feature frame is missing model inputs: {missing_features}")

    frame = frame.merge(
        eligible[["race_id", "idJyoCD", "class_label", "surface"]],
        on="race_id",
        how="inner",
        validate="many_to_one",
    )
    frame["racecourse"] = frame["idJyoCD"].map(COURSES).fillna(frame["idJyoCD"])
    if frame.duplicated(["race_id", "horse_id"]).any():
        raise RuntimeError("Feature assembly produced duplicate race/horse rows")
    if frame["race_id"].nunique() != len(eligible_ids):
        missing_ids = eligible_ids - set(frame["race_id"])
        raise RuntimeError(f"Feature frame missing target races: {len(missing_ids)}")

    months = month_starts(START, END)
    prediction_parts = []
    training_logs = []
    for month in months:
        month_end = month + pd.DateOffset(months=1)
        evaluation = frame[(frame["date"] >= month) & (frame["date"] < month_end)].copy()
        if evaluation.empty:
            training_logs.append(
                {"prediction_month": month.strftime("%Y-%m"), "evaluation_races": 0}
            )
            continue
        predictions, metadata = forecast_ranker(
            frame,
            evaluation,
            features,
            month,
            CALIBRATION_MONTHS,
            "monthly_walk_forward_official_class_filter",
        )
        prediction_parts.append(predictions)
        training_logs.append(
            {
                "prediction_month": month.strftime("%Y-%m"),
                "train_start": metadata["train_start"].strftime("%Y-%m-%d"),
                "train_end": metadata["train_end"].strftime("%Y-%m-%d"),
                "train_races": metadata["train_races"],
                "train_horses": metadata["train_horses"],
                "calibration_start": metadata["calibration_start"].strftime("%Y-%m-%d"),
                "calibration_end": metadata["calibration_end"].strftime("%Y-%m-%d"),
                "calibration_races": metadata["calibration_races"],
                "temperature": metadata["temperature"],
                "calibration_brier": metadata["calibration_brier"],
                "evaluation_races": evaluation["race_id"].nunique(),
                "evaluation_horses": len(evaluation),
            }
        )
        print(
            f"{month:%Y-%m}: train={metadata['train_races']} "
            f"calibration={metadata['calibration_races']} "
            f"evaluation={evaluation['race_id'].nunique()}",
            flush=True,
        )

    predictions = pd.concat(prediction_parts, ignore_index=True)
    predictions["racecourse"] = predictions["idJyoCD"].map(COURSES).fillna(
        predictions["idJyoCD"]
    )
    expected_prediction_races = len(
        eligible[
            (eligible["date"] >= START)
            & (eligible["date"] < END)
        ]
    )
    if predictions["race_id"].nunique() != expected_prediction_races:
        raise RuntimeError(
            f"Predicted {predictions['race_id'].nunique()} of "
            f"{expected_prediction_races} target races"
        )
    predictions.to_parquet(OUTPUT / "retrained_predictions.parquet", index=False)
    pd.DataFrame(training_logs).to_csv(
        OUTPUT / "monthly_training_log.csv", index=False, encoding="utf-8-sig"
    )

    old = pd.read_parquet(BASELINE)
    old = old[old["scenario"].eq(0)].copy()
    old["date"] = pd.to_datetime(old["date"])
    old["race_id"] = old["race_id"].astype(str)
    old = old.merge(
        eligible[["race_id", "idJyoCD", "class_label", "surface"]],
        on="race_id",
        how="inner",
        validate="many_to_one",
    )
    old["racecourse"] = old["idJyoCD"].map(COURSES).fillna(old["idJyoCD"])
    old["ranker_win_probability"] = old["ranker_win_probability"]
    old["prediction_rank"] = old["prediction_rank"]
    old["win_payout"] = old["win_payout"]

    common_races = set(old["race_id"])
    retrained_common = predictions[predictions["race_id"].isin(common_races)].copy()
    old = old[old["race_id"].isin(set(retrained_common["race_id"]))].copy()
    if set(old["race_id"]) != set(retrained_common["race_id"]):
        raise RuntimeError("Filtered-baseline and retrained common race sets differ")

    summaries = [
        {"model": "existing_predictions_filtered_to_eligible_races", **_metrics(old)},
        {"model": "retrained_all_eligible_races", **_metrics(predictions)},
        {"model": "retrained_same_races_as_existing_filtered_baseline", **_metrics(retrained_common)},
    ]
    stratified = (
        _stratified_metrics(old, "existing_predictions_filtered_to_eligible_races")
        + _stratified_metrics(predictions, "retrained_all_eligible_races")
        + _stratified_metrics(
            retrained_common, "retrained_same_races_as_existing_filtered_baseline"
        )
    )
    pd.DataFrame(summaries).to_csv(
        OUTPUT / "baseline_comparison_metrics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(stratified).to_csv(
        OUTPUT / "metrics_by_year_course_surface_class.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report_lines = [
        "# RACEVERSE v3 修正対象・再学習比較",
        "",
        "評価期間: 2021-09-04〜2026-08-30。scenario=0（確定馬場を用いた条件付き評価）。",
        "対象レースは内部クラス対応表とTrackCDによる平地1勝以上。JRA-VAN公式コード表の独立照合は未完了のため、対象集合は暫定。",
        "毎月 expanding-window 再学習、直前3か月を独立温度校正期間とした。モデル入力はselected74＋CXから既定除外列を外した115列。",
        "既存対象のみのフィルター結果と再学習結果は別実験。モデル差の参考比較は共通の既存予測レース集合に限定。",
        "",
        "## 集合と性能",
        "",
        "| 実験 | レース数 | Top1的中率 | 単勝ROI | Top1払戻 | Winner Logloss | Runner Brier | Runner Logloss | AUC | 平均Top1勝率 | ECE(10bin) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        report_lines.append(
            "| {model} | {races:,} | {top1_hit_rate_pct:.2f}% | {top1_roi_pct:.2f}% | ¥{top1_payout_yen:,.0f} | {winner_logloss:.5f} | {runner_brier:.5f} | {runner_logloss:.5f} | {auc:.5f} | {mean_top1_probability:.4f} | {ece_10_bins:.5f} |".format(
                **summary
            )
        )
    report_lines += [
        "",
        f"- 適格対象全体: {len(eligible_ids):,}レース。",
        f"- 既存予測で対象条件も満たす共通集合: {len(common_races):,}レース。既存予測にない適格レースは{len(eligible_ids - common_races):,}レース。",
        "- `metrics_by_year_course_surface_class.csv`に年・競馬場・芝/ダート・クラス別の全指標を記載。",
        "- 年次の学習／校正窓と対象数は`monthly_training_log.csv`を参照。",
        "- 公式コード対応が未確認のため、本結果を最終確定性能として扱わない。公式対応表確認後、対象レース集合が変われば再評価する。",
        "",
        "## 再現用メタデータ",
        "",
        "```json",
        json.dumps(
            {
                "test_start": START.strftime("%Y-%m-%d"),
                "test_end_exclusive": END.strftime("%Y-%m-%d"),
                "months": len(months),
                "features": features,
                "eligible_races_all_dates": len(eligible_ids),
                "evaluation_races": expected_prediction_races,
                "existing_common_races": len(common_races),
                "calibration_months": CALIBRATION_MONTHS,
                "scenario": 0,
                "class_mapping_status": "internal_provisional",
            },
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
    ]
    (OUTPUT / "baseline_comparison.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "eligible_races": len(eligible_ids),
                "predicted_races": predictions["race_id"].nunique(),
                "common_races": len(common_races),
                "summaries": summaries,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
