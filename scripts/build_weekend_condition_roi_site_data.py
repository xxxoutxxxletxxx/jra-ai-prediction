#!/usr/bin/env python3
"""Build weekend-applicable, uniquely profitable course ROI data for the site."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from collections import defaultdict
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACK_NAMES = {
    "01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
    "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉",
}
MODEL_COLUMNS = {
    "ranker": ("Ranker", "Ranker_単勝ROI_pct"),
    "base": ("base", "base_単勝ROI_pct"),
    "formation": ("formation", "formation_単勝ROI_pct"),
    "pace": ("pace", "pace_単勝ROI_pct"),
}
ROI_COLUMNS = {
    "競馬場", "芝ダート", "距離_m", "レース数",
    *(column for _, column in MODEL_COLUMNS.values()),
}


def _read_roi_table(path: Path) -> dict[tuple[str, str, int], dict]:
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = ROI_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing ROI columns in {path}: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                key = (
                    row["競馬場"].strip(),
                    row["芝ダート"].strip(),
                    int(row["距離_m"]),
                )
                bets = int(row["レース数"])
                values = {
                    model: float(row[column])
                    for model, (_, column) in MODEL_COLUMNS.items()
                    if row[column].strip()
                }
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid course ROI row on line {line_number}") from exc
            if not all(math.isfinite(value) for value in values.values()) or bets < 0:
                raise ValueError(f"Invalid course ROI values on line {line_number}")
            if key in result:
                raise ValueError(f"Duplicate course ROI condition on line {line_number}: {key}")
            result[key] = {"bets": bets, "roi_by_model": values}
    return result


def _read_weekend_races(path: Path) -> dict[tuple[str, str, int], str]:
    races = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"race_date", "idJyoCD", "idRaceNum", "selected_model"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing prediction columns in {path}: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                race_date = date.fromisoformat(row["race_date"].strip()).isoformat()
                track_code = row["idJyoCD"].strip().zfill(2)
                race_num = int(row["idRaceNum"])
                model = row["selected_model"].strip().lower()
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid prediction row on line {line_number}") from exc
            if track_code not in TRACK_NAMES or model not in MODEL_COLUMNS:
                raise ValueError(f"Unknown track or model on prediction line {line_number}")
            key = (race_date, track_code, race_num)
            if key in races and races[key] != model:
                raise ValueError(f"Race has conflicting selected models: {key}")
            races[key] = model
    if not races:
        raise ValueError(f"No weekend races in {path}")
    return races


def _read_race_conditions(
    database: Path,
    race_keys: set[tuple[str, str, int]],
) -> dict[tuple[str, str, int], tuple[str, str, int]]:
    dates = sorted({race_date.replace("-", "") for race_date, _, _ in race_keys})
    marks = ",".join("?" for _ in dates)
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as connection:
        rows = connection.execute(
            f"""SELECT idYear || '-' || substr(idMonthDay, 1, 2) || '-' ||
                       substr(idMonthDay, 3, 2), idJyoCD, idRaceNum, TrackCD, Kyori
                FROM NL_RA_RACE
                WHERE idYear || idMonthDay IN ({marks})""",
            dates,
        ).fetchall()
    result = {}
    for race_date, track_code, race_num, track_type, distance in rows:
        track_code = str(track_code).strip().zfill(2)
        key = (str(race_date), track_code, int(race_num))
        code = int(track_type or 0)
        surface = "芝" if 10 <= code <= 22 else "ダート" if 23 <= code <= 29 else None
        if surface is not None:
            result[key] = (TRACK_NAMES.get(track_code, ""), surface, int(distance))
    missing = race_keys - set(result)
    if missing:
        raise ValueError(f"Missing weekend race metadata in {database}: {sorted(missing)}")
    return result


def build_payload(predictions_csv: Path, roi_csv: Path, database: Path) -> dict:
    races = _read_weekend_races(predictions_csv)
    conditions_by_race = _read_race_conditions(database, set(races))
    roi_table = _read_roi_table(roi_csv)

    weekend_conditions = defaultdict(lambda: {"dates": defaultdict(set)})
    for race_key, forecast_model in races.items():
        track, surface, distance = conditions_by_race[race_key]
        condition_key = (track, surface, distance)
        roi = roi_table.get(condition_key)
        if roi is None:
            continue
        over_threshold = [
            model for model, value in roi["roi_by_model"].items() if value > 100
        ]
        if len(over_threshold) != 1 or over_threshold[0] != forecast_model:
            continue
        entry = weekend_conditions[condition_key]
        entry["model"] = forecast_model
        entry["bets"] = roi["bets"]
        entry["win_roi_pct"] = roi["roi_by_model"][forecast_model]
        entry["dates"][race_key[0]].add(race_key[2])

    dates = sorted({race_date for race_date, _, _ in races})
    by_date = {
        race_date: {"conditions": []}
        for race_date in dates
    }
    for (track, surface, distance), entry in weekend_conditions.items():
        for race_date, race_numbers in entry["dates"].items():
            by_date[race_date]["conditions"].append({
                "track": track,
                "surface": surface,
                "distance_m": distance,
                "model": entry["model"],
                "model_label": MODEL_COLUMNS[entry["model"]][0],
                "historical_races": entry["bets"],
                "weekend_races": sorted(race_numbers),
                "win_roi_pct": entry["win_roi_pct"],
            })
    for date_payload in by_date.values():
        date_payload["conditions"].sort(
            key=lambda row: (
                row["track"], row["surface"], row["distance_m"], row["model"]
            )
        )
    return {
        "evaluation_period": "2021年9月〜2026年8月",
        "note": (
            "今週末に実施される競馬場・芝/ダート・距離に一致する過去成績です。"
            "4方式のうち今回使用する1方式だけが単勝回収率100%を超える条件を掲載します。"
            "他方式も100%を超える条件は除外しています。過去実績は将来の利益を保証しません。"
        ),
        "dates": by_date,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument(
        "--roi-csv",
        type=Path,
        default=PROJECT_ROOT / "reports/raceverse/course_roi_all_courses_202109_202608.csv",
    )
    parser.add_argument(
        "--database", type=Path, default=PROJECT_ROOT / "data/raw/race.db"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs/data/weekend-condition-roi.json",
    )
    args = parser.parse_args()
    payload = build_payload(args.predictions_csv, args.roi_csv, args.database)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Wrote weekend ROI conditions: "
        + str(sum(len(item["conditions"]) for item in payload["dates"].values()))
        + f" conditions to {args.output}"
    )


if __name__ == "__main__":
    main()
