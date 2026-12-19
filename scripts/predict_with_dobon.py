#!/usr/bin/env python3
"""Generate immutable B0 and corrected Ranker outputs plus an internal audit log."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Iterable

import pandas as pd
import yaml

from raceverse.dobon.build import build_features
from raceverse.dobon.correction import apply_m5_b2
from raceverse.review.live_features import build_live_review_outputs
from src.ranker_production_predict import (
    DB_PATH,
    predict,
    production_ranker_features,
    write_output,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "dobon_correction.yaml"
FEATURE_CACHE = ROOT / "data" / "cache" / "phase5_f_features.parquet"
OUTPUT_DIR = ROOT / "output"
AUDIT_DIR = OUTPUT_DIR / "dobon"
CODE_FILES = (
    "scripts/predict_with_dobon.py",
    "src/build_feature_cache.py",
    "src/ranker_production_predict.py",
    "src/ranker_walk_forward_backtest.py",
    "src/backtest.py",
    "raceverse/adapters/race_data.py",
    "raceverse/dobon/correction.py",
    "raceverse/dobon/build.py",
    "raceverse/dobon/data.py",
    "raceverse/dobon/groups.py",
    "raceverse/dobon/history.py",
    "raceverse/dobon/bias.py",
    "raceverse/dobon/workouts.py",
    "raceverse/review/features.py",
    "raceverse/review/live_features.py",
    "raceverse/v3/live.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def _read_settings(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict):
        raise ValueError(f"Invalid dobon correction configuration: {path}")
    return settings


def _ensure_new(paths: Iterable[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing prediction artifacts: " + ", ".join(existing)
        )


def _refresh_feature_cache_if_stale() -> None:
    if not FEATURE_CACHE.is_file() or DB_PATH.stat().st_mtime > FEATURE_CACHE.stat().st_mtime:
        subprocess.run(
            [sys.executable, "-m", "src.build_feature_cache", "--model", "F"],
            cwd=ROOT,
            check=True,
        )


def _internal_rows(frame: pd.DataFrame) -> list[dict]:
    records = []
    for row in frame.itertuples(index=False):
        records.append({
            "race_id": str(row.race_id),
            "race_date": pd.Timestamp(row.date).date().isoformat(),
            "horse_id": str(row.horse_id),
            "horse_name": str(row.horse_name),
            "b0_probability": float(row.b0_probability),
            "b0_rank": int(row.b0_rank),
            "corrected_probability": float(row.predicted_win_probability),
            "corrected_rank": int(row.ai_rank),
            "triggered_events": row.dobon_triggered_events.split("|") if row.dobon_triggered_events else [],
            "penalty_rate": float(row.dobon_penalty_rate),
            "top1_changed": bool(row.dobon_top1_changed),
            "uncertain_events": row.dobon_uncertain_events.split("|") if row.dobon_uncertain_events else [],
            "event_status": json.loads(row.dobon_event_status_json),
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=date.fromisoformat, default=date.today())
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument("--output-prefix", default=None, help="Unique output name prefix; defaults to date")
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--correction", dest="correction_enabled", action="store_true")
    choices.add_argument("--no-correction", dest="correction_enabled", action="store_false")
    parser.set_defaults(correction_enabled=None)
    args = parser.parse_args()
    if args.days < 1:
        raise SystemExit("--days must be at least 1")

    start = pd.Timestamp(args.start_date)
    prefix = args.output_prefix or f"predictions_{start:%Y%m%d}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", prefix):
        raise ValueError("--output-prefix may contain only letters, digits, '_' and '-'")
    settings = _read_settings(CONFIG_PATH)
    enabled = settings["enabled"] if args.correction_enabled is None else args.correction_enabled
    b0_path = OUTPUT_DIR / f"{prefix}_b0.csv"
    corrected_path = OUTPUT_DIR / f"{prefix}_corrected.csv"
    audit_path = AUDIT_DIR / f"{prefix}.json"
    _ensure_new((b0_path, corrected_path, audit_path))

    _refresh_feature_cache_if_stale()
    baseline = predict(start, args.days)
    if baseline.empty:
        raise RuntimeError("The production Ranker returned no eligible races")
    if baseline["race_id"].nunique() == 0:
        raise RuntimeError("The production Ranker output has no race identifiers")
    expected_feature_count = len(production_ranker_features())
    if not baseline["feature_count"].eq(expected_feature_count).all():
        raise RuntimeError(
            f"Production output does not use the verified {expected_feature_count}-feature Ranker"
        )

    corrected = baseline.copy()
    feature_hash = None
    event_frame_hash = None
    if enabled:
        live_outputs = build_live_review_outputs(start, DB_PATH)
        figures = live_outputs.horse_features[
            ["race_id", "horse_id", "absolute_speed_figure"]
        ].copy()
        features = build_features(
            DB_PATH, upcoming_from=start, figures=figures
        )
        features["race_id"] = features["race_id"].astype(str)
        features["horse_id"] = features["horse_id"].astype(str)
        keys = baseline[["race_id", "horse_id"]].copy()
        keys["race_id"], keys["horse_id"] = keys["race_id"].astype(str), keys["horse_id"].astype(str)
        selected_features = features.merge(
            keys, on=["race_id", "horse_id"], how="inner", validate="one_to_one"
        )
        corrected = apply_m5_b2(baseline, selected_features, settings)
        event_frame_hash = hashlib.sha256(
            pd.util.hash_pandas_object(
                selected_features.sort_values(["race_id", "horse_id"], kind="stable")
                .reset_index(drop=True),
                index=False,
            ).to_numpy().tobytes()
        ).hexdigest()

    if not FEATURE_CACHE.is_file():
        raise FileNotFoundError(f"Feature cache is missing: {FEATURE_CACHE}")
    feature_hash = sha256_file(FEATURE_CACHE)
    model_hashes = baseline["model_sha256"].dropna().astype(str).unique()
    if len(model_hashes) != 1 or not re.fullmatch(r"[0-9a-f]{64}", model_hashes[0]):
        raise RuntimeError("A single fitted-model SHA-256 was not recorded")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    write_output(baseline, b0_path.name)
    write_output(corrected, corrected_path.name)

    audit = {
        "prediction_start": start.date().isoformat(),
        "days": args.days,
        "enabled": bool(enabled),
        "selected_model": settings["selected_model"] if enabled else "B0",
        "selection_method": settings["selection_method"] if enabled else "none",
        "threshold_source": settings.get("threshold_source") if enabled else None,
        "maximum_penalty_rate": settings.get("maximum_penalty_rate", 0.0) if enabled else 0.0,
        "model_sha256": model_hashes[0],
        "feature_cache": str(FEATURE_CACHE.relative_to(ROOT)),
        "feature_cache_sha256": feature_hash,
        "event_feature_frame_sha256": event_frame_hash,
        "code_sha256": sha256_files([ROOT / item for item in CODE_FILES]),
        "config_sha256": sha256_file(CONFIG_PATH),
        "races": int(baseline["race_id"].nunique()),
        "horses": int(len(baseline)),
        "triggered_horses": int(corrected.get("dobon_triggered", pd.Series(False, index=corrected.index)).sum()),
        "triggered_races": int(corrected.loc[
            corrected.get("dobon_triggered", pd.Series(False, index=corrected.index)),
            "race_id",
        ].nunique()),
        "top1_changed_races": sorted(
            corrected.loc[
                corrected.get("dobon_top1_changed", pd.Series(False, index=corrected.index)),
                "race_id",
            ].astype(str).unique().tolist()
        ),
        "predictions": _internal_rows(corrected) if enabled else [],
        "artifacts": {
            "b0_csv": str(b0_path.relative_to(ROOT)),
            "corrected_csv": str(corrected_path.relative_to(ROOT)),
        },
    }
    with audit_path.open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2)
    print(
        f"Generated {audit['races']} races / {audit['horses']} horses; "
        f"correction triggers {audit['triggered_horses']} horses; "
        f"audit: {audit_path}"
    )


if __name__ == "__main__":
    main()
