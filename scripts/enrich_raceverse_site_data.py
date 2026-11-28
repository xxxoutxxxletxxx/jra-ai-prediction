#!/usr/bin/env python3
"""Add race age and class labels to RACEVERSE site JSON from race.db."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = PROJECT_ROOT / "data/raw/race.db"
GRADE_LABELS = {"A": "G1", "B": "G2", "C": "G3", "D": "リステッド", "L": "リステッド"}
CONDITION_LABELS = {
    "005": "1勝クラス",
    "010": "2勝クラス",
    "016": "3勝クラス",
    "999": "オープン",
}
AGE_LABELS = {"11": "2歳", "12": "3歳", "13": "3歳以上", "14": "4歳以上"}


def race_labels(grade: str, condition_codes: tuple[str, ...], age_code: str) -> tuple[str | None, str | None]:
    race_class = GRADE_LABELS.get((grade or "").strip().upper())
    if race_class is None:
        condition_code = next(
            (code.strip() for code in condition_codes if code.strip() and code.strip() != "000"),
            "",
        )
        race_class = CONDITION_LABELS.get(condition_code)
    age_label = AGE_LABELS.get((age_code or "").strip())
    return race_class, age_label


def race_metadata(payload: dict, db_path: Path) -> dict[tuple[str, str, int], tuple[str | None, str | None]]:
    dates = sorted({
        date_entry["date"].replace("-", "")
        for date_entry in payload.get("dates", [])
    })
    tracks = sorted({
        str(track["code"]).zfill(2)
        for date_entry in payload.get("dates", [])
        for track in date_entry.get("tracks", [])
    })
    if not dates or not tracks:
        return {}

    date_placeholders = ",".join("?" for _ in dates)
    track_placeholders = ",".join("?" for _ in tracks)
    condition_columns = [f"JyokenInfoJyokenCD{index}" for index in (4, 3, 2, 1, 0)]
    query = f"""
        SELECT idYear || idMonthDay, idJyoCD, idRaceNum, GradeCD,
               JyokenInfoSyubetuCD, {", ".join(condition_columns)}
        FROM NL_RA_RACE
        WHERE idYear || idMonthDay IN ({date_placeholders})
          AND idJyoCD IN ({track_placeholders})
    """
    metadata = {}
    with sqlite3.connect(db_path) as connection:
        for row in connection.execute(query, [*dates, *tracks]):
            date_key, track, race_num, grade, age_code, *condition_codes = row
            metadata[(str(date_key), str(track).zfill(2), int(race_num))] = race_labels(
                str(grade or ""), tuple(str(code or "") for code in condition_codes),
                str(age_code or ""),
            )
    return metadata


def enrich_payload(payload: dict, db_path: Path) -> dict:
    metadata = race_metadata(payload, db_path)
    for date_entry in payload.get("dates", []):
        date_key = date_entry["date"].replace("-", "")
        for track in date_entry.get("tracks", []):
            track_code = str(track["code"]).zfill(2)
            for race in track.get("races", []):
                key = (date_key, track_code, int(race["race_num"]))
                if key not in metadata:
                    raise ValueError(f"Race missing from local race DB: {key}")
                race["race_class_name"], race["age_label"] = metadata[key]
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="RACEVERSE site JSON file")
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    enriched = enrich_payload(payload, args.database)
    args.input.write_text(
        json.dumps(enriched, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Added race age and class labels to {args.input}")


if __name__ == "__main__":
    main()
