#!/usr/bin/env python3
"""Build model-specific top-pick ROI conditions for the unified forecast page."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

from raceverse.review.classes import GRADED, class_label

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACK_NAMES = {
    "01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
    "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉",
}
CLASS_NAMES = {
    "newcomer": "新馬", "maiden": "未勝利", "class1": "1勝クラス",
    "class2": "2勝クラス", "class3": "3勝クラス", "open": "オープン",
    "listed": "リステッド", "g1": "G1", "g2": "G2", "g3": "G3",
}
DISTANCE_BANDS = (
    (1000, "1000m以下"), (1150, "1150m"), (1600, "1200〜1600m"),
    (1700, "1700m"), (2500, "1800〜2500m"), (math.inf, "2600m以上"),
)
RACE_KEYS = ("idYear", "idMonthDay", "idJyoCD", "idKaiji", "idNichiji", "idRaceNum")
MIN_BETS = 30
MIN_BETS_GRADED = 10


def _race_id(values: tuple[object, ...]) -> str:
    year, month_day, track, meeting, day, race = values
    return "-".join((
        str(year).strip(),
        str(month_day).strip().zfill(4),
        str(track).strip().zfill(2),
        str(meeting).strip().zfill(2),
        str(day).strip().zfill(2),
        str(race).strip().zfill(2),
    ))


def _number(value: object, field: str, context: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field} for {context}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"Invalid {field} for {context}: {value!r}")
    return number


def _read_history(database: Path, first_year: int, last_year: int):
    uri = f"{database.resolve().as_uri()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        race_columns = {row[1] for row in connection.execute("PRAGMA table_info(NL_RA_RACE)")}
        optional = (
            "TrackCD", "Kyori", "TenkoBabaSibaBabaCD", "TenkoBabaDirtBabaCD",
            "GradeCD", "JyokenInfoJyokenCD4", "JyokenInfoJyokenCD3",
            "JyokenInfoJyokenCD2", "JyokenInfoJyokenCD1", "JyokenInfoJyokenCD0",
            "headMakeDate",
        )
        selected = [
            f"ra.{name}" if name in race_columns else f"'' AS {name}"
            for name in optional
        ]
        settled_clause = "AND ra.headDataKubun = '7'" if "headDataKubun" in race_columns else ""
        query = (
            f"SELECT {', '.join('ra.' + key for key in RACE_KEYS)}, {', '.join(selected)} "
            f"FROM NL_RA_RACE AS ra WHERE ra.idYear BETWEEN ? AND ? {settled_clause} "
            "ORDER BY ra.headMakeDate DESC"
        )
        race_rows = connection.execute(query, (str(first_year), str(last_year))).fetchall()
        pay_columns = {row[1] for row in connection.execute("PRAGMA table_info(NL_HR_PAY)")}
        pay_fields = [
            f"PayTansyo{index}{suffix}"
            for index in range(3)
            for suffix in ("Umaban", "Pay")
        ] + [
            f"PayFukusyo{index}{suffix}"
            for index in range(5)
            for suffix in ("Umaban", "Pay")
        ]
        missing_pay_fields = set(pay_fields) - pay_columns
        if missing_pay_fields:
            raise ValueError(f"NL_HR_PAY is missing fields: {sorted(missing_pay_fields)}")
        pay_rows = connection.execute(
            f"SELECT {', '.join(RACE_KEYS + tuple(pay_fields))} FROM NL_HR_PAY "
            "WHERE idYear BETWEEN ? AND ?",
            (str(first_year), str(last_year)),
        ).fetchall()

    metadata = {}
    for row in race_rows:
        key = tuple(row[:len(RACE_KEYS)])
        race_id = _race_id(key)
        if race_id in metadata:
            continue
        values = row[len(RACE_KEYS):]
        (
            track_code, distance, turf_going, dirt_going, grade,
            *condition_codes, _head_make_date,
        ) = values
        track_type = int(track_code or 0)
        surface = "芝" if 10 <= track_type <= 22 else "ダート" if 23 <= track_type <= 29 else None
        if surface is None:
            continue
        track = str(key[2]).strip().zfill(2)
        if track not in TRACK_NAMES:
            continue
        going_code = int((turf_going if surface == "芝" else dirt_going) or 0)
        going = {1: "良", 2: "稍重", 3: "重", 4: "不良"}.get(going_code, "不明")
        class_key = class_label(str(grade or ""), tuple(str(code or "") for code in condition_codes))
        metadata[race_id] = {
            "class": CLASS_NAMES.get(class_key, "クラス不明"),
            "class_key": class_key,
            "track": TRACK_NAMES[track],
            "surface": surface,
            "distance": _distance_band(int(distance or 0)),
            "going": "良" if going == "良" else "良以外" if going != "不明" else going,
        }

    win_payouts = {}
    place_payouts = {}
    for row in pay_rows:
        race_id = _race_id(tuple(row[:len(RACE_KEYS)]))
        values = row[len(RACE_KEYS):]
        for index in range(3):
            _add_payout(win_payouts, race_id, values[index * 2], values[index * 2 + 1])
        offset = 6
        for index in range(5):
            _add_payout(place_payouts, race_id, values[offset + index * 2], values[offset + index * 2 + 1])
    return metadata, win_payouts, place_payouts


def _distance_band(distance: int) -> str:
    for upper, label in DISTANCE_BANDS:
        if distance <= upper:
            return label
    raise ValueError(f"Unsupported distance: {distance}")


def _add_payout(target: dict, race_id: str, umaban: object, amount: object) -> None:
    try:
        number, payout = int(float(umaban or 0)), float(amount or 0)
    except (TypeError, ValueError):
        return
    if number > 0 and payout > 0:
        target[(race_id, number)] = payout


def aggregate_conditions(
    picks: list[dict],
    metadata: dict[str, dict],
    win_payouts: dict[tuple[str, int], float],
    place_payouts: dict[tuple[str, int], float],
    model_id: str,
) -> list[dict]:
    groups = defaultdict(lambda: {
        "bets": 0, "win_hits": 0, "place_hits": 0, "win_return": 0.0, "place_return": 0.0,
    })
    for pick in picks:
        race_id = str(pick["race_id"])
        if race_id not in metadata:
            raise ValueError(f"Missing race metadata for {model_id} {race_id}")
        umaban = int(pick["umaban"])
        condition = metadata[race_id]
        key = (
            condition["class_key"], condition["class"], condition["track"],
            condition["surface"], condition["distance"], condition["going"],
        )
        group = groups[key]
        group["bets"] += 1
        win = float(win_payouts.get((race_id, umaban), 0.0))
        place = float(place_payouts.get((race_id, umaban), 0.0))
        group["win_hits"] += int(win > 0)
        group["place_hits"] += int(place > 0)
        group["win_return"] += win
        group["place_return"] += place

    result = []
    for key, group in groups.items():
        class_key, class_name, track, surface, distance, going = key
        minimum = MIN_BETS_GRADED if class_key in GRADED else MIN_BETS
        if group["bets"] < minimum:
            continue
        win_roi = group["win_return"] / (group["bets"] * 100) * 100
        if win_roi <= 100:
            continue
        result.append({
            "class": class_name,
            "track": track,
            "surface": surface,
            "distance": distance,
            "going": going,
            "bets": group["bets"],
            "win_hits": group["win_hits"],
            "win_roi_pct": win_roi,
            "place_hits": group["place_hits"],
            "place_roi_pct": group["place_return"] / (group["bets"] * 100) * 100,
        })
    return sorted(result, key=lambda row: (-row["win_roi_pct"], -row["bets"], row["track"]))


def _read_ranker_picks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError(f"No Ranker top1 rows in {path}")
    if len({row["race_id"] for row in rows}) != len(rows):
        raise ValueError(f"Expected one Ranker top1 row per race in {path}")
    return [
        {"race_id": str(row["race_id"]), "umaban": int(row["umaban"]), "date": row["date"][:10]}
        for row in rows
    ]


def _read_raceverse_picks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    rows = [row for row in rows if row.get("level") == "formation_bias"]
    if not rows:
        raise ValueError(f"No formation_bias predictions in {path}")
    races = defaultdict(list)
    for row in rows:
        probability = _number(row.get("p_cal"), "p_cal", row.get("race_id", ""))
        races[str(row["race_id"])].append({
            "race_id": str(row["race_id"]),
            "umaban": int(row["umaban"]),
            "date": str(row["date"])[:10],
            "probability": probability,
        })
    return [
        sorted(entries, key=lambda row: (-row["probability"], row["umaban"]))[0]
        for entries in races.values()
    ]


def _model_entry(model_id: str, label: str, picks: list[dict], conditions: list[dict]) -> dict:
    dates = sorted(pick["date"] for pick in picks)
    return {
        "model_id": model_id,
        "label": label,
        "evaluation_period": f"{dates[0]}〜{dates[-1]}",
        "races": len(picks),
        "conditions": conditions,
    }


def build_payload(
    ranker_top1: Path,
    raceverse_predictions: Path,
    database: Path,
) -> dict:
    ranker_picks = _read_ranker_picks(ranker_top1)
    raceverse_picks = _read_raceverse_picks(raceverse_predictions)
    years = [
        int(pick["date"][:4])
        for pick in ranker_picks + raceverse_picks
    ]
    metadata, win_payouts, place_payouts = _read_history(database, min(years), max(years))
    return {
        "note": (
            "各レースの勝率1位を単勝・複勝それぞれ100円で購入した場合の過去集計です。"
            "確定払戻を使った事後分析であり、将来の利益を示すものではありません。"
            "通常条件は30件以上、G1〜G3は10件以上を掲載しています。"
            "RACEVERSEの成績は週次Formation Biasバックテストで、今回の4馬場別Ranker能力値を"
            "入力した予測そのものの検証ではありません。"
        ),
        "models": [
            _model_entry(
                "ranker_b0_115",
                "Ranker B0",
                ranker_picks,
                aggregate_conditions(ranker_picks, metadata, win_payouts, place_payouts, "ranker_b0_115"),
            ),
            _model_entry(
                "raceverse_formation_bias",
                "RACEVERSE Formation Bias",
                raceverse_picks,
                aggregate_conditions(raceverse_picks, metadata, win_payouts, place_payouts, "raceverse_formation_bias"),
            ),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranker-top1", type=Path, required=True)
    parser.add_argument("--raceverse-predictions", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs" / "data" / "model-condition-roi.json",
    )
    args = parser.parse_args()
    payload = build_payload(args.ranker_top1, args.raceverse_predictions, args.database)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote model condition ROI data to {args.output}")


if __name__ == "__main__":
    main()
