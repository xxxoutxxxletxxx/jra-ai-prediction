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

from scripts import raceverse_v3_ablation as v3_ablation
from scripts import raceverse_v3_integrity_backtest as integrity
from src.backtest import RANKER_MARGIN_CORRECTION_FEATURES
from src.ranker_walk_forward_backtest import CALIBRATION_MONTHS, forecast_ranker, month_starts

START = integrity.START
END = integrity.END
WEIGHT_FEATURES = {
    "rv_last1_abs_fig_w55",
    "rv_mean3_abs_fig_w55",
    "rv_base_ability_w55",
    "rv_last1_weight_adj",
    "rv_weight_adj_today",
}
RESTORED_FURLONG_FEATURES = list(v3_ablation.FURL)
RESTORED_FEATURES = WEIGHT_FEATURES | set(RESTORED_FURLONG_FEATURES)
LEGACY_PACE_FEATURES = {
    "rv_last1_early_pace_z",
    "rv_last1_late_pace_z",
    "rv_apt_early_pace",
    "rv_apt_late_accel",
    "rv_apt_long_spurt",
    "rv_apt_decel",
    "rv_apt_pace_change",
}
FEATURE_SET_COUNTS = {
    "base": 115,
    "weight": 120,
    "furlong": 124,
    "both": 129,
    "furlong_no_legacy_pace": 122,
}
EXPECTED_RACES = 9391
COURSES = integrity.COURSES


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_eligible_frame(feature_set: str):
    """適格レースの特徴量フレームと、構成別の入力特徴量リストを返す。月次・週次の評価で共通に使う。"""
    if feature_set not in FEATURE_SET_COUNTS:
        raise ValueError(f"未知の特徴量構成です: {feature_set}")
    cohort = integrity.load_race_cohort()
    eligible = cohort[cohort["eligible"]].copy()
    eligible_ids = set(eligible["race_id"])
    v3_ablation.load_frame = lambda columns: integrity.load_filtered_frame(eligible_ids, columns)
    frame, base_features = v3_ablation.build_frame(list(RANKER_MARGIN_CORRECTION_FEATURES))

    all_features = [
        feature
        for feature in v3_ablation.arm_features(base_features)["CX"]
        if feature != "last3_race_first_prize"
    ] + RESTORED_FURLONG_FEATURES
    selected_weight_features = (
        WEIGHT_FEATURES if feature_set in {"weight", "both", "furlong_no_legacy_pace"} else set()
    )
    selected_furlong_features = (
        set(RESTORED_FURLONG_FEATURES)
        if feature_set in {"furlong", "both", "furlong_no_legacy_pace"}
        else set()
    )
    selected_additions = selected_weight_features | selected_furlong_features
    features = [
        feature for feature in all_features
        if feature not in RESTORED_FEATURES or feature in selected_additions
    ]
    if feature_set == "furlong_no_legacy_pace":
        features = [feature for feature in features if feature not in LEGACY_PACE_FEATURES]
    expected_features = FEATURE_SET_COUNTS[feature_set]
    if len(features) != expected_features or len(set(features)) != expected_features:
        raise RuntimeError(
            f"{feature_set}構成で想定した{expected_features}個の一意な入力特徴量ではありません: "
            f"{len(features)}"
        )
    missing_features = [feature for feature in features if feature not in frame.columns]
    if missing_features:
        raise RuntimeError(f"特徴量フレームに不足があります: {missing_features}")
    if not selected_additions.issubset(features):
        raise RuntimeError(f"{feature_set}構成に選択した追加特徴量がありません")
    if "last3_race_first_prize" in features:
        raise RuntimeError("既定除外のlast3_race_first_prizeが混入しています")

    frame = frame.merge(
        eligible[["race_id", "idJyoCD", "class_label", "surface"]],
        on="race_id",
        how="inner",
        validate="many_to_one",
    )
    frame["racecourse"] = frame["idJyoCD"].map(COURSES).fillna(frame["idJyoCD"])
    if frame.duplicated(["race_id", "horse_id"]).any():
        raise RuntimeError("特徴量生成後にrace_id・horse_idの重複があります")
    return eligible, frame, features, selected_weight_features, selected_furlong_features


def run(out_dir: Path, feature_set: str) -> None:
    started = time.time()
    if feature_set not in FEATURE_SET_COUNTS:
        raise ValueError(f"未知の特徴量構成です: {feature_set}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"出力先が空ではありません。既存ファイルを保護するため中止します: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    eligible, frame, features, selected_weight_features, selected_furlong_features = (
        build_eligible_frame(feature_set)
    )
    mode = f"monthly_walk_forward_official_class_filter_features_{feature_set}"

    predictions_by_month = []
    training_logs = []
    months = month_starts(START, END)
    for month in months:
        evaluation = frame[
            frame["date"].ge(month) & frame["date"].lt(month + pd.DateOffset(months=1))
        ].copy()
        if evaluation.empty:
            training_logs.append({"prediction_month": month.strftime("%Y-%m"), "evaluation_races": 0})
            continue
        predictions, metadata = forecast_ranker(
            frame,
            evaluation,
            features,
            month,
            CALIBRATION_MONTHS,
            mode,
        )
        predictions_by_month.append(predictions)
        training_logs.append({
            "prediction_month": month.strftime("%Y-%m"),
            "train_start": metadata["train_start"].strftime("%Y-%m-%d"),
            "train_end": metadata["train_end"].strftime("%Y-%m-%d"),
            "train_races": metadata["train_races"],
            "calibration_start": metadata["calibration_start"].strftime("%Y-%m-%d"),
            "calibration_end": metadata["calibration_end"].strftime("%Y-%m-%d"),
            "calibration_races": metadata["calibration_races"],
            "temperature": metadata["temperature"],
            "evaluation_races": evaluation["race_id"].nunique(),
            "evaluation_horses": len(evaluation),
        })
        print(
            f"{month:%Y-%m}: train={metadata['train_races']} "
            f"calibration={metadata['calibration_races']} "
            f"evaluation={evaluation['race_id'].nunique()}",
            flush=True,
        )

    predictions = pd.concat(predictions_by_month, ignore_index=True)
    expected_ids = set(
        eligible.loc[eligible["date"].ge(START) & eligible["date"].lt(END), "race_id"].astype(str)
    )
    actual_ids = set(predictions["race_id"].astype(str))
    if len(expected_ids) != EXPECTED_RACES or actual_ids != expected_ids:
        raise RuntimeError(
            f"対象レース集合が不一致です: expected={len(expected_ids)}, actual={len(actual_ids)}"
        )
    if predictions.duplicated(["race_id", "horse_id"]).any():
        raise RuntimeError("月次予測にrace_id・horse_idの重複があります")
    if not (pd.to_datetime(predictions["model_train_end_date"]) < pd.to_datetime(predictions["date"])).all():
        raise RuntimeError("学習終了日が予測日より前でない行があります")
    if not np.isfinite(pd.to_numeric(predictions["ranker_score"], errors="raise")).all():
        raise RuntimeError("Rankerのraw scoreに非有限値があります")

    predictions_path = out_dir / "retrained_predictions.parquet"
    predictions.to_parquet(predictions_path, index=False)
    pd.DataFrame(training_logs).to_csv(out_dir / "monthly_training_log.csv", index=False)
    manifest = {
        "experiment": f"selected74+CX with {feature_set} feature set",
        "feature_set": feature_set,
        "evaluation_window": [str(START.date()), str(END.date())],
        "target_races": len(expected_ids),
        "target_classes": sorted(integrity.TARGET_CLASSES),
        "features": features,
        "feature_count": len(features),
        "restored_weight_features": sorted(selected_weight_features),
        "restored_furlong_features": [
            feature for feature in RESTORED_FURLONG_FEATURES if feature in selected_furlong_features
        ],
        "retained_three_rv_aptitude_features": [
            feature for feature in (
                "rv_apt_late_accel",
                "rv_apt_long_spurt",
                "rv_apt_pace_change",
            ) if feature in features
        ],
        "excluded_legacy_pace_features": (
            sorted(LEGACY_PACE_FEATURES) if feature_set == "furlong_no_legacy_pace" else []
        ),
        "excluded_feature": "last3_race_first_prize",
        "walk_forward": {
            "refit": "monthly expanding window",
            "calibration_months": CALIBRATION_MONTHS,
            "evaluation_months": len(months),
            "mode": mode,
        },
        "training_cache_sha256": _sha256(integrity.CACHE),
        "ranker_output": str(predictions_path),
        "runtime_sec": time.time() - started,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"Completed {len(features)} features across {len(expected_ids)} races: {predictions_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="特徴量構成別にRankerをwalk-forward評価する")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT
        / "reports/raceverse/simulator_analysis_5y_202109_202609_all_eligible_9391_haron_weight/ranker",
    )
    parser.add_argument(
        "--feature-set",
        choices=sorted(FEATURE_SET_COUNTS),
        default="both",
        help="base=115, weight=120, furlong=124, both=129, furlong_no_legacy_pace=122 features",
    )
    args = parser.parse_args()
    run(args.out, args.feature_set)


if __name__ == "__main__":
    main()
