#!/usr/bin/env python3
"""Build calendar-year ROI by RACEVERSE condition from backtest predictions."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.raceverse_condition_roi import prepare_frame
from scripts.raceverse_market_analysis import top1_rows

CONDITION_COLUMNS = ["クラス", "競馬場", "芝ダート", "距離", "馬場"]
DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "reports/raceverse/weekly_5y_202109_202609"
DEFAULT_OUTPUT = DEFAULT_INPUT / "condition_analysis" / "roi_by_combination_year.csv"
OUTPUT_COLUMNS = [
    "model",
    "year",
    *CONDITION_COLUMNS,
    "bets",
    "win_hits",
    "win_roi_pct",
    "place_hits",
    "place_roi_pct",
]


def build_rows(
    input_dir: Path,
    window_start: str = "2021-09-01",
    window_end: str = "2026-09-01",
    exact_distance: bool = False,
) -> list[dict]:
    frame, _, _ = prepare_frame(
        input_dir,
        (window_start, window_end),
        exact_distance=exact_distance,
    )
    formation = top1_rows(frame[frame["level"] == "formation"], "p_cal").copy()
    formation["year"] = formation["date"].dt.year

    rows = []
    for key, group in formation.groupby(
        ["year", *CONDITION_COLUMNS], observed=True, sort=True
    ):
        year, *condition = key
        bets = len(group)
        rows.append(
            {
                "model": "formation",
                "year": int(year),
                **dict(zip(CONDITION_COLUMNS, condition)),
                "bets": bets,
                "win_hits": int(group["win_payout"].gt(0).sum()),
                "win_roi_pct": float(group["win_payout"].sum() / (bets * 100) * 100),
                "place_hits": int(group["place_payout"].gt(0).sum()),
                "place_roi_pct": float(group["place_payout"].sum() / (bets * 100) * 100),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Backtest output directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--window-start", default="2021-09-01")
    parser.add_argument("--window-end", default="2026-09-01")
    parser.add_argument("--exact-distance", action="store_true")
    args = parser.parse_args()

    rows = build_rows(
        args.input,
        window_start=args.window_start,
        window_end=args.window_end,
        exact_distance=args.exact_distance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} yearly condition rows to {args.output}")


if __name__ == "__main__":
    main()
