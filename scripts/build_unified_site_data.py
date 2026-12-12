#!/usr/bin/env python3
"""Combine Ranker and RACEVERSE forecasts into the single venue-routed site feed."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_site_data import (  # noqa: E402
    DOCS_DATA_DIR,
    JRA_COURSE_NAMES,
    build_horse_entry,
    date_label,
    exclude_race_classes,
)

ROUTING_PATH = PROJECT_ROOT / "configs" / "course_model_routing.json"
RACEVERSE_LATEST = PROJECT_ROOT / "docs" / "data" / "raceverse" / "latest.json"
RANKER_TEMPLATE = PROJECT_ROOT / "output" / "predictions_going-{going}.csv"
GOINGS = ((1, "good"), (2, "yielding"), (3, "soft"), (4, "heavy"))
RACEVERSE_MODEL_ID = "raceverse_formation_bias"
RANKER_MODEL_ID = "ranker_b0_115"


def _probability(value: Any, context: str) -> float:
    try:
        probability = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid probability for {context}: {value!r}") from exc
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f"Invalid probability for {context}: {probability}")
    return probability


def _race_key(date: str, track: str, race_num: Any) -> tuple[str, str, str]:
    try:
        normalized_race = str(int(str(race_num).strip()))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid race number: {race_num!r}") from exc
    track_code = str(track).strip().zfill(2)
    if track_code not in JRA_COURSE_NAMES:
        raise ValueError(f"Unknown JRA track code: {track_code}")
    return date, track_code, normalized_race


def _horse_number(value: Any) -> int:
    try:
        horse_number = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid horse number: {value!r}") from exc
    if horse_number < 1:
        raise ValueError(f"Invalid horse number: {value!r}")
    return horse_number


def load_routing(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    models = config.get("models_by_track")
    if not isinstance(models, dict) or set(models) != set(JRA_COURSE_NAMES):
        raise ValueError("Routing config must define one model for each of the 10 JRA venues")
    if set(models.values()) - {RANKER_MODEL_ID, RACEVERSE_MODEL_ID}:
        raise ValueError("Routing config contains an unsupported model id")
    if config.get("model_labels", {}).get(RANKER_MODEL_ID) is None:
        raise ValueError(f"Missing display label for {RANKER_MODEL_ID}")
    if config.get("model_labels", {}).get(RACEVERSE_MODEL_ID) is None:
        raise ValueError(f"Missing display label for {RACEVERSE_MODEL_ID}")
    return config


def load_ranker_scenarios(
    template: str,
    database: Path,
) -> dict[int, dict[tuple[str, str, str], dict[int, dict[str, str]]]]:
    scenarios = {}
    for going, _ in GOINGS:
        path = Path(template.format(going=going))
        if not path.is_file():
            raise FileNotFoundError(f"Missing Ranker going-{going} CSV: {path}")
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"Ranker going-{going} CSV is empty: {path}")
        eligible_rows = exclude_race_classes(rows, database)
        races: dict[tuple[str, str, str], dict[int, dict[str, str]]] = {}
        for row in eligible_rows:
            key = _race_key(row["race_date"], row["idJyoCD"], row["idRaceNum"])
            number = _horse_number(row["Umaban"])
            race = races.setdefault(key, {})
            if number in race:
                raise ValueError(f"Duplicate Ranker runner {key}/{number} in {path}")
            race[number] = row
        scenarios[going] = races

    reference_keys = set(scenarios[1])
    for going, _ in GOINGS[1:]:
        if set(scenarios[going]) != reference_keys:
            raise ValueError(f"Ranker race sets differ between going scenarios 1 and {going}")
        for key in reference_keys:
            if set(scenarios[going][key]) != set(scenarios[1][key]):
                raise ValueError(f"Ranker runner sets differ for {key} between going scenarios")
    return scenarios


def load_raceverse_races(path: Path) -> dict[tuple[str, str, str], dict[int, dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    result: dict[tuple[str, str, str], dict[int, dict[str, Any]]] = {}
    for date_entry in payload.get("dates", []):
        date = str(date_entry["date"])
        for track in date_entry.get("tracks", []):
            track_code = str(track["code"]).zfill(2)
            for race in track.get("races", []):
                if race.get("model_level") != "formation_bias":
                    raise ValueError(
                        f"Expected RACEVERSE formation_bias for {date}/{track_code}/{race.get('race_num')}"
                    )
                key = _race_key(date, track_code, race["race_num"])
                if key in result:
                    raise ValueError(f"Duplicate RACEVERSE race: {key}")
                horse_map = {}
                for horse in race.get("horses", []):
                    number = _horse_number(horse.get("umaban"))
                    if number in horse_map:
                        raise ValueError(f"Duplicate RACEVERSE runner {key}/{number}")
                    probabilities = horse.get("going_probabilities")
                    if not isinstance(probabilities, dict) or set(probabilities) != {
                        going_key for _, going_key in GOINGS
                    }:
                        raise ValueError(f"Incomplete RACEVERSE going probabilities for {key}/{number}")
                    for _, going_key in GOINGS:
                        probabilities[going_key] = _probability(
                            probabilities[going_key], f"RACEVERSE {key}/{number}/{going_key}"
                        )
                    horse_map[number] = horse
                if not horse_map:
                    raise ValueError(f"No RACEVERSE runners for {key}")
                for _, going_key in GOINGS:
                    total = sum(float(h["going_probabilities"][going_key]) for h in horse_map.values())
                    if abs(total - 1.0) > 1e-6:
                        raise ValueError(f"RACEVERSE {going_key} probabilities do not sum to 1 for {key}")
                result[key] = horse_map
    if not result:
        raise ValueError(f"No RACEVERSE races in {path}")
    return result


def _ranked_entries(
    key: tuple[str, str, str],
    model_id: str,
    ranker_scenarios: dict[int, dict[tuple[str, str, str], dict[int, dict[str, str]]]],
    raceverse_races: dict[tuple[str, str, str], dict[int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    _, track_code, _ = key
    if model_id == RANKER_MODEL_ID:
        scenario_rows = {
            going_key: ranker_scenarios[going][key]
            for going, going_key in GOINGS
        }
        numbers = set(scenario_rows["good"])
        entries = []
        for number in numbers:
            row_by_going = {
                going_key: scenario_rows[going_key][number]
                for _, going_key in GOINGS
            }
            entry = build_horse_entry(row_by_going["good"])
            entry["going_probabilities"] = {
                going_key: _probability(
                    row_by_going[going_key]["predicted_win_probability"],
                    f"Ranker {key}/{number}/{going_key}",
                )
                for _, going_key in GOINGS
            }
            entry["going_bet_decisions"] = {
                going_key: row_by_going[going_key].get("bet_decision") or None
                for _, going_key in GOINGS
            }
            entry["going_bet_reasons"] = {
                going_key: row_by_going[going_key].get("bet_reason") or ""
                for _, going_key in GOINGS
            }
            entry["model_id"] = model_id
            entries.append(entry)
    else:
        raceverse_horses = raceverse_races[key]
        metadata_rows = ranker_scenarios[1].get(key, {})
        entries = []
        for number, horse in raceverse_horses.items():
            metadata = metadata_rows.get(number)
            name = str(horse.get("name") or "").strip()
            if not name:
                raise ValueError(f"Missing RACEVERSE horse name for {key}/{number}")
            probabilities = {
                going_key: _probability(
                    horse["going_probabilities"][going_key],
                    f"RACEVERSE {key}/{number}/{going_key}",
                )
                for _, going_key in GOINGS
            }
            good_probability = probabilities["good"]
            odds = None
            popularity = 0
            kisyu_code = ""
            if metadata is not None:
                metadata_entry = build_horse_entry(metadata)
                odds = metadata_entry["odds"]
                popularity = metadata_entry["popularity"]
                kisyu_code = metadata_entry["kisyu_code"]
            entry = {
                "umaban": number,
                "bamei": name,
                "kisyu_code": kisyu_code,
                "score": round(good_probability, 4),
                "rank": 0,
                "odds": odds,
                "popularity": popularity,
                "expected_value": round(good_probability * odds, 6) if odds else None,
                "attention_flag": False,
                "attention_signal_count": 0,
                "model_id": model_id,
                "going_probabilities": probabilities,
            }
            entries.append(entry)

    for _, going_key in GOINGS:
        total = sum(entry["going_probabilities"][going_key] for entry in entries)
        tolerance = max(1e-6, len(entries) * 0.5e-6 + 1e-12) if model_id == RANKER_MODEL_ID else 1e-6
        if abs(total - 1.0) > tolerance:
            raise ValueError(f"{going_key} probabilities do not sum to 1 for {key}/{track_code}")
    entries.sort(key=lambda entry: (-entry["going_probabilities"]["good"], entry["umaban"]))
    for rank, entry in enumerate(entries, start=1):
        entry["rank"] = rank
    return entries


def _recommendation(dates: dict[str, dict[str, Any]]) -> None:
    for date_data in dates.values():
        candidates = []
        for track_code, track in date_data["tracks"].items():
            for race_num, horses in track["races"].items():
                for horse in horses:
                    candidates.append({
                        "jyo_cd": track_code,
                        "jyo_name": track["name"],
                        "race_num": race_num,
                        **horse,
                    })
        if not candidates:
            raise ValueError(f"No forecast candidates for {date_data['label']}")
        date_data["recommendation"] = max(
            candidates,
            key=lambda horse: (horse["going_probabilities"]["good"], -horse["umaban"]),
        )


def build_payload(
    ranker_scenarios: dict[int, dict[tuple[str, str, str], dict[int, dict[str, str]]]],
    raceverse_races: dict[tuple[str, str, str], dict[int, dict[str, Any]]],
    routing: dict[str, Any],
) -> dict[str, Any]:
    available_keys = set(ranker_scenarios[1]) | set(raceverse_races)
    if not available_keys:
        raise ValueError("No races available for the configured venue/model routing")
    selected_models = {}
    fallback_races = []
    for key in sorted(available_keys):
        preferred = routing["models_by_track"][key[1]]
        preferred_available = key in (
            ranker_scenarios[1] if preferred == RANKER_MODEL_ID else raceverse_races
        )
        selected = preferred if preferred_available else (
            RACEVERSE_MODEL_ID if preferred == RANKER_MODEL_ID else RANKER_MODEL_ID
        )
        selected_models[key] = selected
        if not preferred_available:
            fallback_races.append({
                "date": key[0],
                "track_code": key[1],
                "race_num": key[2],
                "preferred_model": preferred,
                "used_model": selected,
            })

    fallback_keys = {
        (item["date"], item["track_code"], item["race_num"])
        for item in fallback_races
    }
    dates: dict[str, dict[str, Any]] = {}
    for key, model_id in selected_models.items():
        date, track_code, race_num = key
        if model_id == RANKER_MODEL_ID:
            missing = [going for going, _ in GOINGS if key not in ranker_scenarios[going]]
            if missing:
                raise ValueError(f"Missing Ranker scenarios {missing} for selected race {key}")
        elif key not in raceverse_races:
            raise ValueError(f"Missing RACEVERSE race selected by routing: {key}")
        date_data = dates.setdefault(date, {"label": date_label(date), "tracks": {}})
        track = date_data["tracks"].setdefault(
            track_code, {"name": JRA_COURSE_NAMES[track_code], "races": {}}
        )
        track["races"][race_num] = _ranked_entries(
            key, model_id, ranker_scenarios, raceverse_races
        )
        for horse in track["races"][race_num]:
            horse["model_label"] = routing["model_labels"][model_id]
            if key in fallback_keys:
                horse["routing_fallback"] = True

    _recommendation(dates)
    return {
        "updated_at": datetime.now().strftime("%Y/%m/%d %H:%M"),
        "model_routing": {
            "comparison_period": routing["comparison_period"],
            "selection_method": routing["selection_method"],
            "validation_note": routing["validation_note"],
            "model_labels": routing["model_labels"],
            "models_by_track": routing["models_by_track"],
        },
        "routing_fallbacks": fallback_races,
        "dates": dates,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_site_data(
    payload: dict[str, Any],
    data_dir: Path = DOCS_DATA_DIR,
    overwrite_target_archives: bool = False,
) -> None:
    archive_dir = data_dir / "archive"
    latest_path = data_dir / "latest.json"
    index_path = archive_dir / "index.json"
    date_data = payload["dates"]
    archive_paths = {date: archive_dir / f"{date}.json" for date in date_data}
    existing = [str(path) for path in archive_paths.values() if path.exists()]
    if existing and not overwrite_target_archives:
        raise FileExistsError(
            "Refusing to overwrite existing target-date archives: " + ", ".join(existing)
        )

    if index_path.exists():
        existing_index_payload = json.loads(index_path.read_text(encoding="utf-8"))
        existing_index = {
            entry["date"]: entry for entry in existing_index_payload.get("dates", [])
        }
    else:
        existing_index = {}

    for date, structure in date_data.items():
        race_count = sum(len(track["races"]) for track in structure["tracks"].values())
        horse_count = sum(
            len(horses)
            for track in structure["tracks"].values()
            for horses in track["races"].values()
        )
        existing_index[date] = {
            "date": date,
            "label": structure["label"],
            "race_count": race_count,
            "horse_count": horse_count,
        }
        _write_json(archive_paths[date], {"updated_at": payload["updated_at"], "date": date, **structure})

    _write_json(latest_path, payload)
    sorted_dates = sorted(existing_index, reverse=True)
    _write_json(index_path, {
        "updated_at": payload["updated_at"],
        "dates": [existing_index[date] for date in sorted_dates],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranker-csv-template", default=str(RANKER_TEMPLATE))
    parser.add_argument("--raceverse-site-json", type=Path, default=RACEVERSE_LATEST)
    parser.add_argument("--routing", type=Path, default=ROUTING_PATH)
    parser.add_argument("--database", type=Path, default=PROJECT_ROOT / "data" / "raw" / "race.db")
    parser.add_argument("--data-dir", type=Path, default=DOCS_DATA_DIR)
    parser.add_argument(
        "--overwrite-target-archives",
        action="store_true",
        help="Replace archives only for the target dates being rebuilt",
    )
    args = parser.parse_args()

    routing = load_routing(args.routing)
    ranker = load_ranker_scenarios(args.ranker_csv_template, args.database)
    raceverse = load_raceverse_races(args.raceverse_site_json)
    payload = build_payload(ranker, raceverse, routing)
    write_site_data(payload, args.data_dir, args.overwrite_target_archives)
    print(
        f"Unified site data: {len(payload['dates'])} dates, "
        f"{sum(len(track['races']) for date in payload['dates'].values() for track in date['tracks'].values())} races"
    )


if __name__ == "__main__":
    main()
