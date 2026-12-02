"""指数差で上位馬を1〜4頭に分類し、単複・馬連・ワイドの払戻を比較する。"""

from __future__ import annotations

import itertools
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "reports/raceverse_v3/exclude_class1_20261120/predictions.parquet"
DB = ROOT / "data/raw/race.db"
OUT = ROOT / "reports/raceverse_v3/index_gap_betting_20261120"
RACE_KEYS = ["idYear", "idMonthDay", "idJyoCD", "idKaiji", "idNichiji", "idRaceNum"]
INDEX_SCALE = 1000
GAP_CUTOFFS = (30, 60, 100)
TEST_START_YEAR = 2023


def as_int(value: object) -> int:
    if value is None or pd.isna(value):
        return 0
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def pair_key(value: object) -> tuple[int, int] | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith(".0"):
        text = text[:-2]
    text = text.zfill(4)
    if len(text) != 4 or not text.isdigit():
        return None
    first, second = int(text[:2]), int(text[2:])
    if first == 0 or second == 0:
        return None
    return tuple(sorted((first, second)))


def load_payouts() -> tuple[dict, dict, dict, dict, int]:
    single_columns = [
        f"PayTansyo{i}{suffix}" for i in range(3) for suffix in ("Umaban", "Pay")
    ] + [
        f"PayFukusyo{i}{suffix}" for i in range(5) for suffix in ("Umaban", "Pay")
    ]
    pair_columns = [
        f"Pay{kind}{i}{suffix}"
        for kind, count in (("Umaren", 3), ("Wide", 7))
        for i in range(count)
        for suffix in ("Kumi", "Pay")
    ]
    columns = RACE_KEYS + single_columns + pair_columns
    query = (
        f"SELECT {', '.join(columns)} FROM NL_HR_PAY "
        "WHERE idYear BETWEEN '2021' AND '2026' AND headDataKubun IN ('1','2')"
    )
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as connection:
        payouts = pd.read_sql_query(query, connection)

    win: dict[tuple[str, int], int] = {}
    place: dict[tuple[str, int], int] = {}
    umaren: dict[tuple[str, tuple[int, int]], int] = {}
    wide: dict[tuple[str, tuple[int, int]], int] = {}
    payouts["race_id"] = payouts[RACE_KEYS].astype(str).agg("-".join, axis=1)
    for row in payouts.itertuples(index=False):
        values = row._asdict()
        race_id = values["race_id"]
        for index in range(3):
            number, amount = as_int(values[f"PayTansyo{index}Umaban"]), as_int(values[f"PayTansyo{index}Pay"])
            if number and amount:
                win[(race_id, number)] = amount
        for index in range(5):
            number, amount = as_int(values[f"PayFukusyo{index}Umaban"]), as_int(values[f"PayFukusyo{index}Pay"])
            if number and amount:
                place[(race_id, number)] = amount
        for kind, count, target in (("Umaren", 3, umaren), ("Wide", 7, wide)):
            for index in range(count):
                key = pair_key(values[f"Pay{kind}{index}Kumi"])
                amount = as_int(values[f"Pay{kind}{index}Pay"])
                if key is not None and amount:
                    target[(race_id, key)] = amount
    return win, place, umaren, wide, len(payouts)


def build_race_rows() -> tuple[pd.DataFrame, dict]:
    columns = [
        "race_id", "date", "class_label", "umaban", "actual_rank", "target",
        "prediction_rank", "ranker_win_probability", "win_payout",
    ]
    runners = pd.read_parquet(PREDICTIONS, columns=columns)
    runners["date"] = pd.to_datetime(runners["date"])
    runners["umaban"] = pd.to_numeric(runners["umaban"], errors="raise").astype(int)
    runners["prediction_rank"] = pd.to_numeric(runners["prediction_rank"], errors="raise").astype(int)
    runners["index"] = runners["ranker_win_probability"] * INDEX_SCALE
    win, place, umaren, wide, payout_races = load_payouts()

    records = []
    missing_payout_races = 0
    payout_mismatches = 0
    short_field_races = 0
    for race_id, group in runners.groupby("race_id", sort=False):
        ordered = group.sort_values("prediction_rank")
        if ordered["prediction_rank"].duplicated().any():
            raise ValueError(f"duplicate prediction rank: {race_id}")
        ordered = ordered.reset_index(drop=True)
        if len(ordered) < 2:
            continue
        short_field_races += len(ordered) < 5
        first = ordered.iloc[0]
        top = ordered.iloc[:4]
        top1_database_payout = win.get((race_id, int(first["umaban"])), 0)
        top1_parquet_payout = as_int(first["win_payout"])
        row = {
            "race_id": race_id,
            "date": first["date"],
            "year": first["date"].year,
            "class_group": "1勝" if first["class_label"] == "class1" else "2勝以上",
            "field_size": len(ordered),
            "top1_index": float(top.iloc[0]["index"]),
            "top1_target": int(first["target"]),
            "top1_win_payout": top1_database_payout,
            "top1_place_payout": place.get((race_id, int(first["umaban"])), 0),
        }
        available_gaps = min(4, len(ordered) - 1)
        for count in range(1, available_gaps + 1):
            row[f"gap{count}"] = float(
                (ordered.iloc[count - 1]["index"] - ordered.iloc[count]["index"])
            )
        for cutoff in GAP_CUTOFFS:
            leader_count = next(
                (
                    count
                    for count in range(1, available_gaps + 1)
                    if row[f"gap{count}"] >= cutoff
                ),
                0,
            )
            row[f"leader_count_{cutoff}"] = leader_count
            if leader_count:
                selected = top.iloc[:leader_count]
                pairs = list(itertools.combinations(selected["umaban"].astype(int), 2))
                normalized_pairs = [tuple(sorted(pair)) for pair in pairs]
                row[f"umaren_payout_{cutoff}"] = (
                    umaren.get((race_id, normalized_pairs[0]), 0)
                    if leader_count == 2
                    else 0
                )
                row[f"wide_payout_{cutoff}"] = sum(
                    wide.get((race_id, pair), 0) for pair in normalized_pairs
                )
                row[f"wide_hits_{cutoff}"] = sum(
                    wide.get((race_id, pair), 0) > 0 for pair in normalized_pairs
                )
            else:
                row[f"umaren_payout_{cutoff}"] = 0
                row[f"wide_payout_{cutoff}"] = 0
                row[f"wide_hits_{cutoff}"] = 0
        if row["top1_target"] and not row["top1_win_payout"]:
            missing_payout_races += 1
        if top1_database_payout != top1_parquet_payout:
            payout_mismatches += 1
        records.append(row)

    races = pd.DataFrame(records)
    audit = {
        "prediction_races": int(runners["race_id"].nunique()),
        "payout_races": int(payout_races),
        "analyzed_races": int(len(races)),
        "races_with_fewer_than_five_runners": int(short_field_races),
        "winning_top1_without_win_payout": int(missing_payout_races),
        "top1_payout_mismatches_vs_prediction_file": int(payout_mismatches),
    }
    return races, audit


def roi(payout: float, stakes: int) -> float:
    return float(payout / stakes * 100) if stakes else float("nan")


def summarize(races: pd.DataFrame) -> pd.DataFrame:
    scopes = {
        "全期間": races,
        "検証期間_2023-2026": races[races["year"].between(TEST_START_YEAR, 2026)],
    }
    rows = []
    for period, frame in scopes.items():
        for class_group, class_frame in [
            ("全クラス", frame),
            ("1勝クラス", frame[frame["class_group"] == "1勝"]),
            ("2勝クラス以上", frame[frame["class_group"] == "2勝以上"]),
        ]:
            for cutoff in GAP_CUTOFFS:
                cohort_col = f"leader_count_{cutoff}"
                for count in range(1, 5):
                    group = class_frame[class_frame[cohort_col] == count]
                    n = len(group)
                    if not n:
                        rows.append({
                            "period": period, "class_group": class_group,
                            "gap_cutoff_index_points": cutoff, "leader_count": count,
                            "races": 0,
                        })
                        continue
                    row = {
                        "period": period,
                        "class_group": class_group,
                        "gap_cutoff_index_points": cutoff,
                        "leader_count": count,
                        "races": n,
                        "cohort_pct": n / len(class_frame) * 100 if len(class_frame) else 0.0,
                        "mean_boundary_gap": group[f"gap{count}"].mean(),
                        "mean_top1_index": group["top1_index"].mean(),
                    }
                    if count == 1:
                        win_stake = n * 100
                        place_stake = n * 100
                        row.update({
                            "win_hit_pct": group["top1_target"].mean() * 100,
                            "win_roi_pct": roi(group["top1_win_payout"].sum(), win_stake),
                            "place_hit_pct": (group["top1_place_payout"] > 0).mean() * 100,
                            "place_roi_pct": roi(group["top1_place_payout"].sum(), place_stake),
                        })
                    if count == 2:
                        row.update({
                            "umaren_hit_pct": (group[f"umaren_payout_{cutoff}"] > 0).mean() * 100,
                            "umaren_roi_pct": roi(group[f"umaren_payout_{cutoff}"].sum(), n * 100),
                        })
                    if count >= 2:
                        ticket_count = count * (count - 1) // 2
                        wide_hit_races = (group[f"wide_hits_{cutoff}"] > 0).sum()
                        row.update({
                            "wide_hit_race_pct": wide_hit_races / n * 100,
                            "wide_hit_tickets": int(group[f"wide_hits_{cutoff}"].sum()),
                            "wide_ticket_count": n * ticket_count,
                            "wide_roi_pct": roi(
                                group[f"wide_payout_{cutoff}"].sum(),
                                n * ticket_count * 100,
                            ),
                        })
                    rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_roi_by_date(
    frame: pd.DataFrame,
    payout_column: str,
    stake_per_race: int,
    dates: pd.Index,
    seed: int,
    repetitions: int = 5000,
) -> tuple[float, float]:
    daily = frame.groupby("date")[payout_column].sum().reindex(dates, fill_value=0)
    daily_stakes = (
        frame.groupby("date").size().reindex(dates, fill_value=0) * stake_per_race
    )
    payouts = daily.to_numpy(dtype=float)
    stakes = daily_stakes.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, repetitions, 250):
        size = min(250, repetitions - start)
        indices = rng.integers(0, len(dates), size=(size, len(dates)))
        sample_stakes = stakes[indices].sum(axis=1)
        sample_payouts = payouts[indices].sum(axis=1)
        valid = sample_stakes > 0
        samples.extend((sample_payouts[valid] / sample_stakes[valid] * 100).tolist())
    return tuple(float(value) for value in np.percentile(samples, [2.5, 97.5]))


def annual_summary(races: pd.DataFrame, cutoff: int = 30) -> pd.DataFrame:
    rows = []
    for year, year_frame in races[races["year"].between(TEST_START_YEAR, 2026)].groupby("year"):
        for count in range(1, 5):
            group = year_frame[year_frame[f"leader_count_{cutoff}"] == count]
            n = len(group)
            row = {"year": int(year), "leader_count": count, "races": n}
            if count == 1 and n:
                row.update({
                    "win_hit_pct": group["top1_target"].mean() * 100,
                    "win_roi_pct": roi(group["top1_win_payout"].sum(), n * 100),
                    "place_hit_pct": (group["top1_place_payout"] > 0).mean() * 100,
                    "place_roi_pct": roi(group["top1_place_payout"].sum(), n * 100),
                })
            if count == 2 and n:
                row.update({
                    "umaren_hit_pct": (group[f"umaren_payout_{cutoff}"] > 0).mean() * 100,
                    "umaren_roi_pct": roi(group[f"umaren_payout_{cutoff}"].sum(), n * 100),
                })
            if count >= 2 and n:
                ticket_count = count * (count - 1) // 2
                row.update({
                    "wide_hit_race_pct": (group[f"wide_hits_{cutoff}"] > 0).mean() * 100,
                    "wide_roi_pct": roi(
                        group[f"wide_payout_{cutoff}"].sum(),
                        n * ticket_count * 100,
                    ),
                })
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    races, audit = build_race_rows()
    summary = summarize(races)
    summary.to_csv(OUT / "leader_group_returns.csv", index=False)
    annual_summary(races).to_csv(OUT / "annual_returns_cutoff30.csv", index=False)
    oos = races[races["year"].between(TEST_START_YEAR, 2026)]
    dates = pd.Index(oos["date"].drop_duplicates().sort_values())
    ci_rows = []
    for count in range(1, 5):
        group = oos[oos["leader_count_30"] == count]
        if not len(group):
            continue
        metrics = []
        if count == 1:
            metrics = [
                ("単勝", "top1_win_payout", 100),
                ("複勝", "top1_place_payout", 100),
            ]
        if count == 2:
            metrics = [
                ("馬連", "umaren_payout_30", 100),
                ("ワイド", "wide_payout_30", 100),
            ]
        if count >= 3:
            metrics = [
                ("ワイド", "wide_payout_30", count * (count - 1) // 2 * 100),
            ]
        for name, payout_column, stake in metrics:
            low, high = bootstrap_roi_by_date(
                group, payout_column, stake, dates, seed=30 + count
            )
            ci_rows.append({
                "leader_count": count,
                "bet_type": name,
                "races": len(group),
                "roi_pct": roi(group[payout_column].sum(), len(group) * stake),
                "ci95_low_pct": low,
                "ci95_high_pct": high,
            })
    pd.DataFrame(ci_rows).to_csv(OUT / "roi_ci95_cutoff30.csv", index=False)
    (OUT / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(summary[
        (summary["period"] == "検証期間_2023-2026")
        & (summary["class_group"] == "全クラス")
    ].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
