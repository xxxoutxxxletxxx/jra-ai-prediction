#!/usr/bin/env python3
"""Production prediction: Model B plus non-JRA dirt graded-race form.

予想対象は2勝クラス以上の平地(2勝・3勝・オープン・リステッド・G1〜G3)。1勝クラス・未勝利・新馬・障害は
学習・校正・予想のすべてから除く(過去走の特徴量の計算には含める)。従来の検証済みModel B 115特徴量に、
JRAダートG1〜G3のみ有効な地方・海外ダート重賞の既往特徴量を加える(計118列)。`--baseline-74` は従来の74特徴量(予備)。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from raceverse.review.classes import PREDICTION_CLASSES, class_label as race_class_label
from src.backtest import (
    RANKER_MARGIN_CORRECTION_FEATURES,
    RANKER_MARGIN_CORRECTION_FEATURE_COUNT,
    build_v1_features,
    load_data,
    race_id,
    race_key,
    valid_result,
)
from src.betting_rules import decide_bet, reason_text
from src.ranker_walk_forward_backtest import (
    CALIBRATION_MONTHS,
    forecast_ranker,
)

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "raw" / "race.db"
OUTPUT_DIR = ROOT / "output"
JRA_CODES = {f"{index:02d}" for index in range(1, 11)}
HISTORY_START_YEAR = 2012  # 検証済みモデルBの特徴量キャッシュ(2012年〜)と同じ履歴で作る
MODEL_B_EXCLUDED_FEATURES = {
    "last3_race_first_prize", "rv_base_ability_w55", "rv_last1_abs_fig_w55",
    "rv_last1_weight_adj", "rv_mean3_abs_fig_w55", "rv_weight_adj_today",
}
MODEL_B_FEATURE_COUNT = 115
MODEL_B_MODE = "production_as_of_model_b"
DIRT_GRADE_MODEL_NAME = "Production Model B + non-JRA dirt grade"
DIRT_GRADE_MODEL_MODE = MODEL_B_MODE + "+non_jra_dirt_grade"
LOGGER = logging.getLogger(__name__)
ATTENTION_FEATURES = (
    "rv_early_position_ability",
    "rv_dist_apt_n",
    "career_places",
    "rv_effective_races",
    "races_last_365d",
)
ATTENTION_QUANTILE = 0.75
ATTENTION_MIN_SIGNALS = 2


def _race_first_prize(row: pd.Series) -> float:
    value = row.get("race_first_prize", 0)
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _class_label_for_race(row: dict) -> str | None:
    codes = tuple(
        str(row.get(f"race_JyokenInfoJyokenCD{index}") or "").strip().zfill(3)
        for index in (4, 3, 2, 1, 0)
    )
    grade = str(row.get("race_GradeCD") or "").strip()
    return race_class_label(grade, codes)


def _prediction_feature_rows(data: list[dict], prediction_start: pd.Timestamp) -> list[dict]:
    confirmed = {race_key(row) for row in data if valid_result(row)}
    return [
        row for row in data
        if (
            valid_result(row)
            and row["date"] < prediction_start.date()
        ) or (
            row["date"] >= prediction_start.date()
            and race_key(row) not in confirmed
        )
    ]


def _prepare_frame(prediction_start: pd.Timestamp, days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """学習行(予想開始日より前の確定済み2勝クラス以上)と予想行(期間内の未確定2勝クラス以上)を返す。

    特徴量は1勝クラス以下・未勝利・新馬の過去走も含めて計算し、そのあとで行を2勝クラス以上に絞る。
    """
    data, _, _ = load_data(DB_PATH, min_year=HISTORY_START_YEAR)
    prediction_end = prediction_start + pd.Timedelta(days=days)
    data = [
        row for row in data
        if str(row.get("idJyoCD", "")).zfill(2) in JRA_CODES
        and row["date"] < prediction_end.date()
    ]
    # 確定済みレースでは着順のある出走だけを使い(取消・除外・過去の出馬表の行は特徴量計算に入れない。検証済みの特徴量キャッシュと同じ)、
    # 出馬表の行は予想期間内で結果のないレースのものだけを使う。
    data = _prediction_feature_rows(data, prediction_start)
    rows = build_v1_features(data, include_unfinished=True)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("特徴量を生成できるレースデータがありません")
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame[frame["idJyoCD"].astype(str).str.zfill(2).isin(JRA_CODES)].copy()
    frame = frame[~frame["surface"].astype(str).str.contains("障", na=False)].copy()
    class_by_race = {race_id(row): _class_label_for_race(row) for row in data}
    frame["race_class_label"] = frame["race_id"].map(class_by_race)
    training = frame[
        (frame["date"] < prediction_start)
        & (frame["actual_rank"] > 0)
        & (pd.to_numeric(frame["odds"], errors="coerce") > 0)
        & (frame["headDataKubun"].astype(str) == "7")
        & frame["race_class_label"].isin(PREDICTION_CLASSES)
        & (frame.apply(_race_first_prize, axis=1) > 8_000_000)
    ].copy()
    upcoming_all = frame[
        (frame["date"] >= prediction_start)
        & (frame["date"] < prediction_end)
        & (frame["actual_rank"].fillna(0) <= 0)
        & (frame["Umaban"].fillna(0).astype(int) > 0)
        & frame["horse_name"].astype(str).str.strip().ne("")
        & (frame.apply(_race_first_prize, axis=1) > 8_000_000)
    ].copy()
    unknown = upcoming_all["race_class_label"].isna()
    if unknown.any():
        LOGGER.warning(
            "クラスを判定できないため予想対象外にしたレース: %s",
            upcoming_all.loc[unknown, "race_id"].drop_duplicates().tolist(),
        )
    upcoming = upcoming_all[upcoming_all["race_class_label"].isin(PREDICTION_CLASSES)].copy()
    return training, upcoming


def model_b_features() -> list[str]:
    """モデルBの115特徴量(74 + 回顧34 + 馬場適性3 + 地方・海外10 − 除外6)。"""
    from raceverse.review.features import PRODUCTION_COLUMNS
    from raceverse.v3.live import EXTERNAL_COLUMNS, GOING_COLUMNS

    features = (
        list(RANKER_MARGIN_CORRECTION_FEATURES) + list(PRODUCTION_COLUMNS)
        + list(GOING_COLUMNS) + list(EXTERNAL_COLUMNS)
    )
    selected = [name for name in features if name not in MODEL_B_EXCLUDED_FEATURES]
    if len(selected) != MODEL_B_FEATURE_COUNT or len(set(selected)) != MODEL_B_FEATURE_COUNT:
        raise RuntimeError(f"モデルBの特徴量が{MODEL_B_FEATURE_COUNT}個の一意な列ではありません: {len(selected)}")
    return selected


def production_ranker_features() -> list[str]:
    """Model B features plus non-JRA dirt-grade form for JRA dirt G1-G3."""
    from raceverse.v3.external import NON_JRA_DIRT_GRADE_SHADOW_COLUMNS

    features = model_b_features() + list(NON_JRA_DIRT_GRADE_SHADOW_COLUMNS)
    if len(features) != MODEL_B_FEATURE_COUNT + len(NON_JRA_DIRT_GRADE_SHADOW_COLUMNS):
        raise RuntimeError("Production Ranker feature count is inconsistent")
    if len(features) != len(set(features)):
        raise RuntimeError("Production Ranker features contain duplicate columns")
    return features


def _load_grade_model_features(config_path: Path) -> dict[str, tuple[str, list[str]]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_grade_models = {"g1": "B19", "g3": "B10"}
    if config.get("grade_models") != expected_grade_models:
        raise ValueError(f"Grade model mapping must be {expected_grade_models}")

    manifest_path = ROOT / config["feature_manifest"]
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if manifest_hash != config.get("feature_manifest_sha256"):
        raise RuntimeError(f"Feature manifest hash mismatch: {manifest_path}")

    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = {row["configuration"]: row for row in csv.DictReader(handle)}
    required = {"B00", "B10", "B19"}
    if not required.issubset(rows):
        raise RuntimeError(f"Feature manifest is missing configurations: {sorted(required - rows.keys())}")

    from raceverse.v3.live import GOING_COLUMNS

    strict_base = [name for name in model_b_features() if name not in GOING_COLUMNS]
    base_features = json.loads(rows["B00"]["remaining_features_json"])
    if base_features != strict_base:
        raise RuntimeError("Manifest B00 does not match the current 112-feature strict-as-of base")

    loaded = {}
    for grade, configuration in expected_grade_models.items():
        row = rows[configuration]
        features = json.loads(row["remaining_features_json"])
        dropped = json.loads(row["dropped_features_json"])
        expected_features = [name for name in base_features if name not in set(dropped)]
        if (
            int(row["strict_asof_feature_count"]) != len(features)
            or int(row["dropped_count"]) != len(dropped)
            or features != expected_features
            or len(features) != len(set(features))
            or any(name in GOING_COLUMNS for name in features)
        ):
            raise RuntimeError(f"Invalid exact feature configuration for {configuration}")
        loaded[grade] = (configuration, features)
    return loaded


def _validate_features(training: pd.DataFrame, upcoming: pd.DataFrame,
                       expected: list[str] | None = None) -> None:
    check_count = expected is None
    expected = list(RANKER_MARGIN_CORRECTION_FEATURES) if expected is None else list(expected)
    missing_train = [name for name in expected if name not in training.columns]
    missing_upcoming = [name for name in expected if name not in upcoming.columns]
    if missing_train or missing_upcoming:
        raise RuntimeError(
            f"Ranker特徴量不足: training={missing_train}, upcoming={missing_upcoming}"
        )
    if check_count and len(expected) != RANKER_MARGIN_CORRECTION_FEATURE_COUNT:
        raise RuntimeError(
            f"検証済みbaselineの特徴量数が{RANKER_MARGIN_CORRECTION_FEATURE_COUNT}ではありません: {len(expected)}"
        )
    if training[expected].isna().all(axis=0).any():
        missing_values = [name for name in expected if training[name].isna().all()]
        raise RuntimeError(f"学習データのRanker特徴量が全欠損です: {missing_values}")


def _add_attention_flags(training: pd.DataFrame, upcoming: pd.DataFrame) -> pd.DataFrame:
    """Past-only, informational flag; it never changes ranks or probabilities."""
    missing_train = [name for name in ATTENTION_FEATURES if name not in training]
    missing_upcoming = [name for name in ATTENTION_FEATURES if name not in upcoming]
    if missing_train or missing_upcoming:
        raise RuntimeError(
            f"注意フラグ用特徴量不足: training={missing_train}, upcoming={missing_upcoming}"
        )
    thresholds = training[list(ATTENTION_FEATURES)].apply(
        pd.to_numeric, errors="coerce"
    ).quantile(ATTENTION_QUANTILE)
    if thresholds.isna().any():
        missing = thresholds[thresholds.isna()].index.tolist()
        raise RuntimeError(f"注意フラグ閾値を計算できない特徴量があります: {missing}")
    high_count = pd.Series(0, index=upcoming.index, dtype="int8")
    for feature in ATTENTION_FEATURES:
        values = pd.to_numeric(upcoming[feature], errors="coerce")
        high_count = high_count.add(values.gt(thresholds[feature]).fillna(False).astype("int8"))
    result = upcoming.copy()
    result["attention_signal_count"] = high_count
    result["attention_flag"] = (
        result["prediction_rank"].le(3)
        & result["attention_signal_count"].ge(ATTENTION_MIN_SIGNALS)
    )
    return result


def _finalize(
    upcoming: pd.DataFrame,
    metadata: dict,
    features: list[str],
    selected_model: str = "Production Model B",
    attention_training: pd.DataFrame | None = None,
) -> pd.DataFrame:
    upcoming = upcoming.copy()
    if attention_training is not None:
        upcoming = _add_attention_flags(attention_training, upcoming)
    else:
        upcoming["attention_signal_count"] = 0
        upcoming["attention_flag"] = False
    upcoming["predicted_win_probability"] = upcoming["ranker_win_probability"]
    upcoming["ai_rank"] = upcoming["prediction_rank"]
    upcoming["Odds"] = pd.to_numeric(upcoming["odds"], errors="coerce")
    upcoming["popularity"] = pd.to_numeric(upcoming["Ninki"], errors="coerce").fillna(0).astype(int)
    upcoming["calibration_temperature"] = metadata["temperature"]
    upcoming["feature_count"] = len(features)
    upcoming["selected_model"] = selected_model
    upcoming["model_train_start_date"] = metadata.get("model_train_start_date", "")
    upcoming = upcoming.sort_values(["date", "race_id", "ai_rank"])
    LOGGER.info(
        "Ranker: features=%d, train_horses=%d, races=%d, predictions=%d",
        len(features),
        metadata["train_horses"],
        upcoming["race_id"].nunique(),
        len(upcoming),
    )
    return upcoming


def _attach_dobon(training: pd.DataFrame, upcoming: pd.DataFrame, prediction_start: pd.Timestamp, groups: tuple,
                  figures: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """A/Bテスト用: ドボン特徴(`raceverse.dobon`)のグループを学習行・予想行へ結合する。出馬表の行は結果なしで特徴を作る。"""
    from raceverse.dobon.build import build_features
    from raceverse.dobon.groups import group_features

    columns = group_features(groups)
    extra = build_features(DB_PATH, upcoming_from=prediction_start, figures=figures)[["race_id", "horse_id"] + columns]
    keys = ["race_id", "horse_id"]
    extra["race_id"], extra["horse_id"] = extra["race_id"].astype(str), extra["horse_id"].astype(str)
    merged_training = training.merge(extra, on=keys, how="left", validate="one_to_one")
    merged_upcoming = upcoming.merge(extra, on=keys, how="left", validate="one_to_one")
    if len(merged_upcoming) and merged_upcoming[columns].isna().all(axis=1).all():
        raise RuntimeError("ドボン特徴が予想行に1行も結合できません(race_id/horse_idの形式か、出馬表の読み込みを確認してください)")
    return merged_training, merged_upcoming, columns


def predict_scenarios(
    prediction_start: pd.Timestamp,
    days: int = 2,
    scenarios: tuple = (None,),
    baseline_74: bool = False,
    dobon_groups: tuple = (),
    grade_model_config: Path | None = None,
) -> dict:
    """シナリオ -> 予想。scenario は None(レースごとの公表済みの馬場。無効なら良) または 1良 2稍重 3重 4不良。

    4シナリオは同じ学習データ・同じモデル仕様で、馬場適性の特徴だけを想定馬場に差し替えて独立に予測する(結果は混ぜない)。
    dobon_groups: 追加するドボン特徴のグループ(既定は空=本番モデルBのまま。`raceverse.dobon.groups.FEATURE_GROUPS` のキー)。
    """
    training, upcoming = _prepare_frame(prediction_start, days)
    if upcoming.empty:
        LOGGER.warning("指定期間に未確定の対象レースがありません")
        return {scenario: upcoming for scenario in scenarios}
    if baseline_74 and dobon_groups:
        raise ValueError("--baseline-74 と --dobon-groups は同時に使えません")
    if grade_model_config is not None and (baseline_74 or dobon_groups):
        raise ValueError("Grade-specific models cannot be combined with baseline-74 or dobon features")
    if baseline_74:
        features = list(RANKER_MARGIN_CORRECTION_FEATURES)
        frames = {scenario: (training, upcoming) for scenario in scenarios}
    else:
        from raceverse.review.features import PRODUCTION_COLUMNS
        from raceverse.review.live_features import (
            attach_review_features,
            build_live_review_features,
            build_live_review_outputs,
        )
        from raceverse.v3.external import NON_JRA_DIRT_GRADE_SHADOW_COLUMNS
        from raceverse.v3.live import (
            EXTERNAL_COLUMNS,
            GOING_COLUMNS,
            attach_v3_features,
            build_live_v3_features,
            gate_non_jra_dirt_grade_features,
        )

        features = production_ranker_features()
        outputs = build_live_review_outputs(prediction_start, DB_PATH)
        review = build_live_review_features(prediction_start, DB_PATH, outputs=outputs)
        base_training, base_upcoming, _ = attach_review_features(training, upcoming, review, PRODUCTION_COLUMNS)
        if dobon_groups:
            base_training, base_upcoming, extra_columns = _attach_dobon(
                base_training, base_upcoming, prediction_start, tuple(dobon_groups),
                outputs.horse_features[["race_id", "horse_id", "absolute_speed_figure"]],
            )
            features = features + extra_columns
        v3 = build_live_v3_features(
            outputs,
            prediction_start,
            DB_PATH,
            include_non_jra_dirt_grade_shadow=True,
        )
        frames = {}
        for scenario in scenarios:
            scenario_training, scenario_upcoming, _ = attach_v3_features(
                base_training,
                base_upcoming,
                v3,
                scenario,
                list(GOING_COLUMNS)
                + list(EXTERNAL_COLUMNS)
                + list(NON_JRA_DIRT_GRADE_SHADOW_COLUMNS),
            )
            scenario_training = gate_non_jra_dirt_grade_features(scenario_training)
            scenario_upcoming = gate_non_jra_dirt_grade_features(scenario_upcoming)
            frames[scenario] = (scenario_training, scenario_upcoming)

    grade_model_features = (
        _load_grade_model_features(grade_model_config)
        if grade_model_config is not None else None
    )
    results = {}
    for scenario, (scenario_training, scenario_upcoming) in frames.items():
        if grade_model_features is None:
            _validate_features(scenario_training, scenario_upcoming, features)
            predictions, metadata = forecast_ranker(
                scenario_training,
                scenario_upcoming,
                features,
                prediction_start,
                CALIBRATION_MONTHS,
                "production_as_of" if baseline_74 else DIRT_GRADE_MODEL_MODE + ("+dobon:" + ",".join(dobon_groups) if dobon_groups else ""),
            )
            results[scenario] = _finalize(
                predictions,
                metadata,
                features,
                selected_model="Production Model B" if baseline_74 else DIRT_GRADE_MODEL_NAME,
                attention_training=None if baseline_74 else scenario_training,
            )
            continue

        if "race_class_label" not in scenario_upcoming:
            raise RuntimeError("Grade-specific routing requires official SQLite race_class_label values")
        grouped_predictions = []
        override_grades = set(grade_model_features)
        dirt_graded = (
            scenario_upcoming["surface"].astype(str).str.lower().str.contains("dirt|ダート", regex=True)
            & scenario_upcoming["race_class_label"].astype(str).str.lower().isin({"g1", "g2", "g3"})
        )
        default_upcoming = scenario_upcoming[
            ~scenario_upcoming["race_class_label"].astype(str).isin(override_grades)
            | dirt_graded
        ]
        model_groups = []
        if not default_upcoming.empty:
            model_groups.append(("Production Model B", features, default_upcoming, None))
        for grade, (selected_model, grade_features) in grade_model_features.items():
            grade_upcoming = scenario_upcoming[
                (scenario_upcoming["race_class_label"].astype(str) == grade)
                & ~dirt_graded
            ]
            if not grade_upcoming.empty:
                model_groups.append((selected_model, grade_features, grade_upcoming, selected_model))

        for selected_model, grade_features, grade_upcoming, configured in model_groups:
            _validate_features(scenario_training, grade_upcoming, grade_features)
            mode = (
                DIRT_GRADE_MODEL_MODE
                if configured is None
                else MODEL_B_MODE + f"+ablation:{selected_model}"
            )
            predictions, metadata = forecast_ranker(
                scenario_training,
                grade_upcoming,
                grade_features,
                prediction_start,
                CALIBRATION_MONTHS,
                mode,
            )
            metadata["model_train_start_date"] = pd.to_datetime(
                scenario_training["date"]
            ).min().date().isoformat()
            grouped_predictions.append(
                _finalize(
                    predictions,
                    metadata,
                    grade_features,
                    DIRT_GRADE_MODEL_NAME if configured is None else selected_model,
                    attention_training=scenario_training,
                )
            )
        results[scenario] = pd.concat(grouped_predictions, ignore_index=True).sort_values(
            ["date", "race_id", "ai_rank"]
        )
    return results


def predict(prediction_start: pd.Timestamp, days: int = 2, baseline_74: bool = False, dobon_groups: tuple = ()) -> pd.DataFrame:
    return predict_scenarios(prediction_start, days, (None,), baseline_74, dobon_groups)[None]


def write_output(predictions: pd.DataFrame, filename: str = "predictions.csv") -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    columns = [
        "race_date", "idJyoCD", "競馬場名", "idRaceNum", "Umaban", "Bamei",
        "KisyuCode", "predicted_win_probability", "ai_rank", "Odds", "人気",
        "expected_value", "bet_decision", "bet_reason_code", "bet_reason",
        "ranker_score", "model_train_end_date", "evaluation_mode",
        "calibration_temperature", "feature_count", "selected_model",
        "model_train_start_date", "model_sha256", "race_class_label",
        "attention_flag", "attention_signal_count",
    ]
    with (OUTPUT_DIR / filename).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for _, row in predictions.iterrows():
            raw_odds = float(row["Odds"]) if pd.notna(row["Odds"]) else 0.0
            win_odds = raw_odds / 10.0 if raw_odds > 0 else None
            probability = float(row["predicted_win_probability"])
            bet_decision = bet_reason_code = bet_reason = ""
            if int(row["ai_rank"]) == 1:
                should_bet, bet_reason_code = decide_bet(win_odds, probability)
                bet_decision = "BET" if should_bet else "SKIP"
                bet_reason = reason_text(bet_reason_code)
            writer.writerow({
                "race_date": row["date"].date().isoformat(),
                "idJyoCD": str(row["idJyoCD"]).zfill(2),
                "競馬場名": str(row.get("racecourse", "")),
                "idRaceNum": str(row["idRaceNum"]),
                "Umaban": str(int(row["Umaban"])),
                "Bamei": str(row["horse_name"]),
                "KisyuCode": str(row.get("KisyuCode", "")),
                "predicted_win_probability": f"{probability:.6f}",
                "ai_rank": str(int(row["ai_rank"])),
                "Odds": f"{win_odds:.1f}" if win_odds is not None else "",
                "人気": str(int(row["popularity"])),
                "expected_value": f"{probability * win_odds:.6f}" if win_odds is not None else "",
                "bet_decision": bet_decision,
                "bet_reason_code": bet_reason_code,
                "bet_reason": bet_reason,
                "ranker_score": f"{float(row['ranker_score']):.6f}",
                "model_train_end_date": row["model_train_end_date"],
                "evaluation_mode": row["evaluation_mode"],
                "calibration_temperature": row["calibration_temperature"],
                "feature_count": int(row["feature_count"]) if "feature_count" in row and pd.notna(row["feature_count"]) else len(RANKER_MARGIN_CORRECTION_FEATURES),
                "selected_model": str(row.get("selected_model", "Production Model B")),
                "model_train_start_date": str(row.get("model_train_start_date", "")),
                "model_sha256": str(row.get("model_sha256", "")),
                "race_class_label": str(row.get("race_class_label", "")),
                "attention_flag": str(bool(row.get("attention_flag", False))).lower(),
                "attention_signal_count": int(row.get("attention_signal_count", 0)),
            })
    LOGGER.info("予想出力: %s (%d頭、%dレース)", OUTPUT_DIR / filename, len(predictions), predictions["race_id"].nunique())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the production Ranker (Model B: 2勝クラス以上のみ学習・予想)")
    parser.add_argument(
        "--start-date",
        type=date.fromisoformat,
        default=date.today(),
        help="Prediction window start date (YYYY-MM-DD; default: today)",
    )
    parser.add_argument("--days", type=int, default=2, help="Prediction window length")
    parser.add_argument(
        "--going-scenario", default="published", choices=["published", "1", "2", "3", "4", "all"],
        help="馬場: published=レースごとの公表済みの馬場(無効なら良) / 1良 2稍重 3重 4不良=その馬場を想定 / all=4つを独立に予測して "
             "output/predictions_going-{1..4}.csv に出力(結果は混ぜない。predictions.csv は更新しない)",
    )
    parser.add_argument(
        "--baseline-74", action="store_true",
        help="予備: 従来の74特徴量で予測する(回顧・馬場適性の特徴を使わない。モデルBの特徴量構築が失敗したときの切り分け用。学習・予想は同じく2勝クラス以上)",
    )
    parser.add_argument(
        "--dobon-groups", default="",
        help="A/Bテスト用: モデルBの115特徴量に追加するドボン特徴のグループ(カンマ区切り or all。既定は追加なし=本番のまま)。"
             "geldw/biasd は当日の馬体重・先行レース結果が必要で、前日までの週次予想では欠損になる",
    )
    parser.add_argument(
        "--grade-model-config", type=Path, default=None,
        help="任意: GradeCDからG1/G3モデルを切り替える設定。未指定時は現行Production Model Bのまま",
    )
    parser.add_argument(
        "--output-filename", default="predictions.csv",
        help="出力CSV名。既存の predictions.csv を保護する場合は別名を指定",
    )
    args = parser.parse_args()
    if args.days < 1:
        raise SystemExit("--days must be at least 1")
    from raceverse.dobon.groups import FEATURE_GROUPS

    dobon_groups = tuple(FEATURE_GROUPS) if args.dobon_groups == "all" else tuple(g for g in args.dobon_groups.split(",") if g)
    unknown = [g for g in dobon_groups if g not in FEATURE_GROUPS]
    if unknown:
        raise SystemExit(f"--dobon-groups に未知のグループがあります: {unknown} (選択肢: {', '.join(FEATURE_GROUPS)}, all)")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prediction_start = pd.Timestamp(args.start_date)
    if args.going_scenario == "all":
        scenarios = (1, 2, 3, 4)
    elif args.going_scenario == "published":
        scenarios = (None,)
    else:
        scenarios = (int(args.going_scenario),)
    results = predict_scenarios(
        prediction_start, args.days, scenarios, args.baseline_74, dobon_groups,
        args.grade_model_config,
    )
    for scenario, frame in results.items():
        if frame.empty:
            LOGGER.info("予想対象レース(2勝クラス以上)は0件です（DBの出馬表更新が必要です）")
            write_output(frame, args.output_filename)
            continue
        output_filename = (
            f"predictions_going-{scenario}.csv"
            if args.going_scenario == "all" else args.output_filename
        )
        write_output(frame, output_filename)


if __name__ == "__main__":
    main()
