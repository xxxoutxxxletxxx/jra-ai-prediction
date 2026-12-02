from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from raceverse.adapters import existing_ability
from raceverse.config import load_config
from raceverse.pipeline import prepare
from raceverse.backtest import run_backtest

PREDICTIONS = ROOT / "reports/raceverse_v3/data_integrity_20261114/retraining/retrained_predictions.parquet"
HISTORICAL_ABILITY = ROOT / "data/cache/raceverse/ability_oof_weekly.parquet"
CONFIG = ROOT / "configs/raceverse_weekly.yaml"
START = pd.Timestamp("2021-09-01")
END = pd.Timestamp("2026-09-01")
EXPECTED_RACES = 9391
LEVELS = ["base", "formation", "pace"]
ABILITY_COLUMNS_WEEKLY = ["race_id", "horse_id", "ability_score", "score_available_at", "model_training_cutoff"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_ability_table(predictions_path: Path = PREDICTIONS) -> tuple[pd.DataFrame, dict]:
    predictions = pd.read_parquet(
        predictions_path,
        columns=["race_id", "date", "horse_id", "ranker_score", "model_train_end_date", "evaluation_mode"],
    )
    predictions["date"] = pd.to_datetime(predictions["date"])
    predictions["model_train_end_date"] = pd.to_datetime(predictions["model_train_end_date"])
    if predictions.duplicated(["race_id", "horse_id"]).any():
        raise ValueError("Ranker予測にrace_id・horse_idの重複があります")
    if predictions["race_id"].nunique() != EXPECTED_RACES:
        raise ValueError(f"対象レース数が想定と異なります: {predictions['race_id'].nunique()}")
    modes = set(predictions["evaluation_mode"].dropna().astype(str))
    if len(modes) != 1 or not next(iter(modes)).startswith("monthly_walk_forward_official_class_filter"):
        raise ValueError(f"想定した月次walk-forward予測ではありません: {sorted(modes)}")
    if not (predictions["model_train_end_date"] < predictions["date"]).all():
        raise ValueError("Ranker予測に未来または当日以降の学習データがあります")
    if not predictions["date"].ge(START).all() or not predictions["date"].lt(END).all():
        raise ValueError("Ranker予測が指定評価期間外にあります")

    historical = pd.read_parquet(HISTORICAL_ABILITY)
    historical["score_available_at"] = pd.to_datetime(historical["score_available_at"])
    historical["model_training_cutoff"] = pd.to_datetime(historical["model_training_cutoff"])
    historical = historical[historical["score_available_at"] < START].copy()
    if not (historical["model_training_cutoff"] < historical["score_available_at"]).all():
        raise ValueError("評価期間前の週次能力値にas-of違反があります")

    evaluation = pd.DataFrame({
        "race_id": predictions["race_id"].astype(str),
        "horse_id": predictions["horse_id"].astype(str),
        "ability_score": pd.to_numeric(predictions["ranker_score"], errors="raise").astype(float),
        "score_available_at": predictions["date"],
        "model_training_cutoff": predictions["model_train_end_date"],
    })
    table = pd.concat(
        [historical[existing_ability.ABILITY_COLUMNS], evaluation[existing_ability.ABILITY_COLUMNS]],
        ignore_index=True,
    )
    if table.duplicated(["race_id", "horse_id"]).any():
        raise ValueError("評価期間前の能力値と再学習予測に重複キーがあります")
    if not table["ability_score"].map(pd.notna).all():
        raise ValueError("能力スコアに欠損があります")
    return table, {
        "prediction_rows": len(predictions),
        "target_races": int(predictions["race_id"].nunique()),
        "historical_ability_rows": len(historical),
        "ability_rows_total": len(table),
    }


def build_weekly_ability_table(path: Path) -> tuple[pd.DataFrame, dict]:
    """全期間を同じRankerの週次walk-forwardで作った能力テーブルを検証して返す。"""
    table = pd.read_parquet(path)
    keep = ABILITY_COLUMNS_WEEKLY + [c for c in table.columns if c.startswith("ability_") and c != "ability_score"]
    table = table[keep]
    table["score_available_at"] = pd.to_datetime(table["score_available_at"])
    table["model_training_cutoff"] = pd.to_datetime(table["model_training_cutoff"])
    if table.duplicated(["race_id", "horse_id"]).any():
        raise ValueError("週次能力テーブルにrace_id・horse_idの重複があります")
    if not (table["model_training_cutoff"] < table["score_available_at"]).all():
        raise ValueError("週次能力テーブルにas-of違反があります")
    if not table[[c for c in table.columns if c.startswith("ability_")]].apply(lambda s: s.between(0, 1).all()).all():
        raise ValueError("能力スコアが0〜1の範囲外です")
    evaluation = table[table["score_available_at"].ge(START) & table["score_available_at"].lt(END)]
    if evaluation["race_id"].nunique() != EXPECTED_RACES:
        raise ValueError(f"評価期間のレース数が想定と異なります: {evaluation['race_id'].nunique()}")
    return table[[c for c in table.columns if c not in {"week_start"}]], {
        "ability_rows_total": len(table),
        "evaluation_rows": len(evaluation),
        "target_races": int(evaluation["race_id"].nunique()),
        "target_race_ids": sorted(evaluation["race_id"].unique()),
    }


def run(out_dir: Path, simulations: int, predictions_path: Path = PREDICTIONS, levels: list[str] | None = None,
        weekly_ability_path: Path | None = None) -> None:
    predictions_path = predictions_path.resolve()
    levels = list(levels or LEVELS)
    allowed_existing = {"ranker"}
    if out_dir.exists():
        existing = {path.name for path in out_dir.iterdir()}
        if existing - allowed_existing:
            raise FileExistsError(f"既存の実験出力を保護するため中止します: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if weekly_ability_path is not None:
        weekly_ability_path = weekly_ability_path.resolve()
        ability_table, counts = build_weekly_ability_table(weekly_ability_path)
        expected_races = set(counts.pop("target_race_ids"))
    else:
        ability_table, counts = build_ability_table(predictions_path)
        expected_races = set(pd.read_parquet(predictions_path, columns=["race_id"])["race_id"].astype(str))
    ability_path = out_dir / "ability_oof_v3_all_eligible.parquet"
    ability_table.to_parquet(ability_path, index=False)

    def load_custom_ability_table(path: Path = HISTORICAL_ABILITY) -> pd.DataFrame:
        del path
        return pd.read_parquet(ability_path)

    existing_ability.load_weekly_ability_table = load_custom_ability_table
    config = load_config(CONFIG)
    config.backtest.test_start = str(START.date())
    config.backtest.test_end = str(END.date())
    config.backtest.n_simulations = simulations
    config.random_seed = 42

    # max_store_races suppresses use/save of the shared store cache while retaining all races.
    prepared = prepare(config, use_cache=True, max_store_races=2**31 - 1)
    backtest_dir = out_dir / "backtest"
    summary = run_backtest(
        prepared,
        out_dir=backtest_dir,
        n_sims=simulations,
        levels=levels,
        test_start=str(START.date()),
        test_end=str(END.date()),
    )

    predictions = pd.read_csv(backtest_dir / "predictions.csv", dtype={"race_id": str})
    actual_races = set(predictions["race_id"])
    missing = expected_races - actual_races
    unexpected = actual_races - expected_races
    if missing or unexpected or len(actual_races) != EXPECTED_RACES:
        raise RuntimeError(
            f"予測対象集合が一致しません: expected={len(expected_races)}, actual={len(actual_races)}, "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )
    level_counts = predictions.groupby("level")["race_id"].nunique().to_dict()
    if level_counts != {level: EXPECTED_RACES for level in levels}:
        raise RuntimeError(f"方式別の予測レース数が一致しません: {level_counts}")

    manifest = {
        "experiment": "RACEVERSE v0.6 all eligible evaluation races",
        "target_races": EXPECTED_RACES,
        "added_races_vs_previous": 3415,
        "levels": levels,
        "n_simulations": simulations,
        "random_seed": 42,
        "refit_unit": config.refit_unit,
        "evaluation_window": [str(START.date()), str(END.date())],
        "ability_source": (
            {
                "evaluation_period": f"122-feature Ranker weekly walk-forward, per-week min-max 0..1 ({weekly_ability_path.relative_to(ROOT)})",
                "historical_pre_evaluation": "same weekly 122-feature Ranker and scaling",
            }
            if weekly_ability_path is not None else {
                "evaluation_period": f"Ranker monthly walk-forward raw ranker_score from {predictions_path.relative_to(ROOT)}",
                "historical_pre_evaluation": "existing weekly OOF ability scores",
            }
        ),
        "class_filter": "internal official_class_filter; official-code source verification remains outstanding",
        "note": "New experiment; not directly comparable as a pure extension of the earlier 5,976-race weekly-Ranker run.",
        "inputs": {
            str((weekly_ability_path or predictions_path).relative_to(ROOT)): _sha256(weekly_ability_path or predictions_path),
            **({} if weekly_ability_path is not None else {str(HISTORICAL_ABILITY.relative_to(ROOT)): _sha256(HISTORICAL_ABILITY)}),
            str(CONFIG.relative_to(ROOT)): _sha256(CONFIG),
        },
        "counts": counts,
        "predicted_races_by_level": level_counts,
        "summary": summary,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    logging.info("完了: %dレースを各方式で予測 -> %s", EXPECTED_RACES, backtest_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="RACEVERSEを内部適格9,391レースで再評価する")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "reports/raceverse/simulator_analysis_5y_202109_202609_all_eligible_9391",
    )
    parser.add_argument("--sims", type=int, default=10_000)
    parser.add_argument("--ranker-predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--weekly-ability", type=Path, default=None,
                        help="全期間を週次Rankerで作った0〜1能力テーブル(指定時は履歴の既存OOFを使わない)")
    parser.add_argument("--levels", default=",".join(LEVELS), help="カンマ区切りのRACEVERSE方式")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args.out, args.sims, args.ranker_predictions, args.levels.split(","), args.weekly_ability)


if __name__ == "__main__":
    main()
