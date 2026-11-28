#!/usr/bin/env python3
"""Build public RACEVERSE condition data from the checked-in backtest CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "reports/raceverse/weekly_5y_202109_202609/condition_analysis/roi_by_combination.csv"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "docs/data/raceverse/conditions.json"
CONDITION_COLUMNS = ("クラス", "競馬場", "芝ダート", "距離", "馬場")
REQUIRED_COLUMNS = {
    "model",
    *CONDITION_COLUMNS,
    "bets",
    "win_hits",
    "win_hit_rate_pct",
    "place_hit_rate_pct",
    "win_roi_pct",
    "place_roi_pct",
    "win_roi_first_half_pct",
    "win_roi_second_half_pct",
}
MIN_BETS = 30
# 重賞は開催数が少ないため、少ない件数の条件も掲載する
GRADED_CLASSES = {"G1", "G2", "G3"}
MIN_BETS_GRADED = 10


def _number(value: str, column: str, line_number: int) -> float | None:
    if not value.strip():
        return None
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid {column} on CSV line {line_number}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"Invalid {column} on CSV line {line_number}: {value!r}")
    return number


def build_payload(
    input_path: Path,
    tracks: set[str] | None = None,
    exclude_classes: set[str] | None = None,
    include_below_threshold: bool = False,
    minimum_bets: int | None = None,
    yearly_input_path: Path | None = None,
) -> dict:
    if minimum_bets is not None and minimum_bets < 1:
        raise ValueError("minimum_bets must be at least 1")
    yearly_input_path = yearly_input_path or input_path.with_name("roi_by_combination_year.csv")
    yearly_by_condition: dict[tuple[str, ...], list[dict]] = {}
    yearly_required = {
        "model",
        "year",
        *CONDITION_COLUMNS,
        "bets",
        "win_hits",
        "place_hits",
        "win_roi_pct",
        "place_roi_pct",
    }
    with yearly_input_path.open(encoding="utf-8-sig", newline="") as yearly_file:
        yearly_reader = csv.DictReader(yearly_file)
        missing_columns = yearly_required - set(yearly_reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"Missing columns in {yearly_input_path}: {', '.join(sorted(missing_columns))}"
            )
        for line_number, row in enumerate(yearly_reader, start=2):
            if row["model"].strip() != "formation":
                continue
            try:
                year = int(row["year"])
                bets = int(row["bets"])
                win_hits = int(row["win_hits"])
                place_hits = int(row["place_hits"])
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Invalid annual statistic on CSV line {line_number}") from exc
            if bets < 1:
                raise ValueError(f"Invalid bets on CSV line {line_number}: {bets}")
            condition_key = tuple(row[column].strip() for column in CONDITION_COLUMNS)
            if any(not value for value in condition_key):
                raise ValueError(f"Missing condition label on CSV line {line_number}")
            win_roi = _number(row["win_roi_pct"], "win_roi_pct", line_number)
            place_roi = _number(row["place_roi_pct"], "place_roi_pct", line_number)
            if win_roi is None or place_roi is None:
                raise ValueError(f"Missing annual ROI on CSV line {line_number}")
            yearly_by_condition.setdefault(condition_key, []).append(
                {
                    "year": year,
                    "bets": bets,
                    "win_hits": win_hits,
                    "win_roi_pct": win_roi,
                    "place_hits": place_hits,
                    "place_roi_pct": place_roi,
                }
            )
    for annual_rows in yearly_by_condition.values():
        annual_rows.sort(key=lambda row: row["year"])

    conditions = []
    with input_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Missing columns in {input_path}: {', '.join(sorted(missing_columns))}")

        for line_number, row in enumerate(reader, start=2):
            try:
                bets = int(row["bets"])
            except ValueError as exc:
                raise ValueError(f"Invalid bets on CSV line {line_number}: {row['bets']!r}") from exc
            try:
                win_hits = int(row["win_hits"])
            except ValueError as exc:
                raise ValueError(f"Invalid win_hits on CSV line {line_number}: {row['win_hits']!r}") from exc
            hit_rate = _number(row["win_hit_rate_pct"], "win_hit_rate_pct", line_number)
            if hit_rate is None:
                raise ValueError(f"Missing win_hit_rate_pct on CSV line {line_number}")
            place_hit_rate = _number(row["place_hit_rate_pct"], "place_hit_rate_pct", line_number)
            if place_hit_rate is None:
                raise ValueError(f"Missing place_hit_rate_pct on CSV line {line_number}")
            roi = _number(row["win_roi_pct"], "win_roi_pct", line_number)
            if roi is None:
                raise ValueError(f"Missing win_roi_pct on CSV line {line_number}")
            place_roi = _number(row["place_roi_pct"], "place_roi_pct", line_number)
            if place_roi is None:
                raise ValueError(f"Missing place_roi_pct on CSV line {line_number}")
            minimum = minimum_bets or (
                MIN_BETS_GRADED if row["クラス"].strip() in GRADED_CLASSES else MIN_BETS
            )
            if bets < minimum or (roi <= 100 and not include_below_threshold):
                continue

            model = row["model"].strip()
            if model != "formation":
                continue
            values = {column: row[column].strip() for column in CONDITION_COLUMNS}
            if not model or any(not value for value in values.values()):
                raise ValueError(f"Missing condition label on CSV line {line_number}")
            if tracks is not None and values["競馬場"] not in tracks:
                continue
            if exclude_classes and values["クラス"] in exclude_classes:
                continue
            condition_key = tuple(values[column] for column in CONDITION_COLUMNS)
            yearly = yearly_by_condition.get(condition_key)
            if not yearly:
                raise ValueError(
                    f"Missing yearly results for condition on CSV line {line_number}: "
                    f"{condition_key}"
                )
            conditions.append(
                {
                    "model": model,
                    "class": values["クラス"],
                    "track": values["競馬場"],
                    "surface": values["芝ダート"],
                    "distance": values["距離"],
                    "going": values["馬場"],
                    "bets": bets,
                    "win_hits": win_hits,
                    "win_hit_rate_pct": hit_rate,
                    "place_hit_rate_pct": place_hit_rate,
                    "win_roi_pct": roi,
                    "place_roi_pct": place_roi,
                    "yearly": yearly,
                    "win_roi_first_half_pct": _number(
                        row["win_roi_first_half_pct"], "win_roi_first_half_pct", line_number
                    ),
                    "win_roi_second_half_pct": _number(
                        row["win_roi_second_half_pct"], "win_roi_second_half_pct", line_number
                    ),
                }
            )

    conditions.sort(
        key=lambda row: (
            -row["win_roi_pct"],
            -row["bets"],
            row["model"],
            row["class"],
            row["track"],
            row["surface"],
            row["distance"],
            row["going"],
        )
    )
    payload = {
        "evaluation_period": "2021年9月〜2026年8月",
        "minimum_bets": minimum_bets or MIN_BETS,
        "minimum_bets_graded": minimum_bets or MIN_BETS_GRADED,
        "highlight_roi_pct": 100,
        "conditions": conditions,
    }
    if tracks is not None:
        payload["tracks"] = sorted(tracks)
    return payload


def _csv_set(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--yearly-input", type=Path, default=None,
                        help="年別条件CSV(既定: --input と同じフォルダーの roi_by_combination_year.csv)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tracks", type=_csv_set, default=None,
                        help="表示する競馬場をカンマ区切りで指定(例: 東京,京都)")
    parser.add_argument("--exclude-classes", type=_csv_set, default=set(),
                        help="除外するクラスをカンマ区切りで指定(例: 1勝クラス)")
    parser.add_argument("--include-below-100", action="store_true",
                        help="回収率100%以下の条件も含める(100%超は表示側で強調)")
    parser.add_argument("--minimum-bets", type=int, default=None,
                        help="条件を掲載する最低件数(指定時は全クラスに適用)")
    args = parser.parse_args()

    payload = build_payload(
        args.input,
        yearly_input_path=args.yearly_input,
        tracks=args.tracks,
        exclude_classes=args.exclude_classes,
        include_below_threshold=args.include_below_100,
        minimum_bets=args.minimum_bets,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(payload['conditions'])} conditions to {args.output}")


if __name__ == "__main__":
    main()
