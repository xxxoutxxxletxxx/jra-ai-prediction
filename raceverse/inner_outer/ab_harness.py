"""A/Bテスト用ハーネス: 基準モデルB(2勝以上・115特徴量)に回顧特徴量グループを個別にON/OFFして月次walk-forwardする。

既存の `scripts/raceverse_v3_furlong_weight_retrain.build_eligible_frame("base")` と `forecast_ranker` をそのまま使い、既存ファイルは変更しない。
評価終了日だけ `integrity.END` を差し替えて未使用期間(2026-09以降)まで特徴量を読む。
"""

from __future__ import annotations

import itertools
import time
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

from raceverse.inner_outer.asof_features import FEATURE_GROUPS
from raceverse.inner_outer.run_facts import OUT_DIR as FACT_DIR

GROUP_LABELS = {"A1": "bias", "A2": "lane", "A3": "dist", "A4": "incid"}
PREDICTION_COLUMNS = [
    "race_id", "horse_id", "date", "umaban", "target", "actual_rank", "odds", "win_payout", "ranker_score",
    "ranker_win_probability", "prediction_rank", "class_label", "surface", "racecourse", "current_distance",
    "field_size", "la_n3", "ed_n3", "bx_n3", "ob_n_last1",
]


def all_configs() -> List[str]:
    names = ["A0"]
    for size in range(1, 5):
        names += ["+".join(combo) for combo in itertools.combinations(GROUP_LABELS, size)]
    return names


def config_features(name: str, base: Sequence[str]) -> List[str]:
    features = list(base)
    if name != "A0":
        for key in name.split("+"):
            features += FEATURE_GROUPS[GROUP_LABELS[key]]
    return features


def build_frame(end: pd.Timestamp):
    """2勝クラス以上の評価・学習フレームと、基準115特徴量の一覧(終了日は排他)。"""
    from scripts import raceverse_v3_furlong_weight_retrain as retrain
    from scripts import raceverse_v3_integrity_backtest as integrity

    integrity.END = end
    _, frame, base_features, _, _ = retrain.build_eligible_frame("base")
    frame = frame[~frame["class_label"].eq("class1")].copy()
    asof = pd.read_parquet(FACT_DIR / "asof_features.parquet")
    frame = frame.merge(asof, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    return frame.reset_index(drop=True), base_features


def run_config(frame: pd.DataFrame, features: List[str], months: Sequence[pd.Timestamp], path: Path) -> None:
    from src.ranker_walk_forward_backtest import CALIBRATION_MONTHS, forecast_ranker

    parts = []
    started = time.time()
    for month in months:
        evaluation = frame[frame["date"].ge(month) & frame["date"].lt(month + pd.DateOffset(months=1))].copy()
        if evaluation.empty:
            continue
        predictions, _ = forecast_ranker(frame, evaluation, features, month, CALIBRATION_MONTHS, "inner_outer_ab")
        parts.append(predictions[[c for c in PREDICTION_COLUMNS if c in predictions.columns]])
    result = pd.concat(parts, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(path, index=False)
    print(f"{path.stem}: {len(features)} features, {result['race_id'].nunique()} races, {time.time() - started:.0f}s", flush=True)
