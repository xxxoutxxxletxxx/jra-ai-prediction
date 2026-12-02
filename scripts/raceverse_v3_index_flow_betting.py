"""指数1位から下位評価へ流す馬券を、相対指数差で比較する。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from raceverse_v3_index_gap_betting import load_payouts

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "reports/raceverse_v3/exclude_class1_20261120/predictions.parquet"
OUT = ROOT / "reports/raceverse_v3/index_flow_betting_20261120"
PARTNER_COUNTS = (2, 3, 4)
GAP_EDGES = (0, 5, 10, 15, 20, 25, 30, 40, 50, np.inf)
GAP_LABELS = ("0-5%", "5-10%", "10-15%", "15-20%", "20-25%", "25-30%", "30-40%", "40-50%", "50%+")
GAP_THRESHOLDS = (0, 5, 10, 15, 20, 25, 30, 40, 50)
GAP_FEATURES = {
    "1-2位": "gap12_pct",
    "2-3位": "gap23_pct",
    "3-4位": "gap34_pct",
    "4-5位": "gap45_pct",
    "5-6位": "gap56_pct",
}
TEST_YEARS = (2023, 2024, 2025, 2026)
MIN_TRAIN_RACES = 300


def build_observations() -> pd.DataFrame:
    columns = [
        "race_id", "date", "class_label", "umaban", "prediction_rank",
        "ranker_win_probability",
    ]
    runners = pd.read_parquet(PREDICTIONS, columns=columns)
    runners["date"] = pd.to_datetime(runners["date"])
    runners["umaban"] = pd.to_numeric(runners["umaban"], errors="raise").astype(int)
    runners["prediction_rank"] = pd.to_numeric(
        runners["prediction_rank"], errors="raise"
    ).astype(int)
    _, _, umaren, wide, _ = load_payouts()
    payout_tables = {"馬連": umaren, "ワイド": wide}

    observations = []
    for race_id, group in runners.groupby("race_id", sort=False):
        ordered = group.sort_values("prediction_rank").reset_index(drop=True)
        if ordered["prediction_rank"].duplicated().any():
            raise ValueError(f"duplicate prediction rank: {race_id}")
        if len(ordered) < 3:
            continue
        top_probability = float(ordered.iloc[0]["ranker_win_probability"])
        if top_probability <= 0:
            raise ValueError(f"non-positive top probability: {race_id}")
        second_probability = float(ordered.iloc[1]["ranker_win_probability"])
        relative_gap_pct = (top_probability - second_probability) / top_probability * 100
        if relative_gap_pct < -1e-8:
            raise ValueError(f"prediction rank does not match probability: {race_id}")
        adjacent_gaps = {}
        for rank in range(1, 6):
            if len(ordered) > rank:
                upper = float(ordered.iloc[rank - 1]["ranker_win_probability"])
                lower = float(ordered.iloc[rank]["ranker_win_probability"])
                gap = (upper - lower) / top_probability * 100
                if gap < -1e-8:
                    raise ValueError(f"prediction rank does not match probability: {race_id}")
                adjacent_gaps[f"gap{rank}{rank + 1}_pct"] = max(0.0, gap)
        first_number = int(ordered.iloc[0]["umaban"])
        first = ordered.iloc[0]
        for partner_count in PARTNER_COUNTS:
            if len(ordered) < partner_count + 1:
                continue
            partners = ordered.iloc[1 : partner_count + 1]["umaban"].astype(int)
            pairs = [
                tuple(sorted((first_number, partner_number)))
                for partner_number in partners
            ]
            row = {
                "race_id": race_id,
                "date": first["date"],
                "year": first["date"].year,
                "class_group": "1勝" if first["class_label"] == "class1" else "2勝以上",
                "partner_count": partner_count,
                "relative_gap_pct": max(0.0, relative_gap_pct),
                **adjacent_gaps,
            }
            for bet_type, payout_table in payout_tables.items():
                payouts = [
                    payout_table.get((race_id, pair), 0)
                    for pair in pairs
                ]
                row[f"{bet_type}_payout"] = sum(payouts)
                row[f"{bet_type}_hit_tickets"] = sum(value > 0 for value in payouts)
            observations.append(row)
    return pd.DataFrame(observations)


def roi(payout: float, races: int, partners: int) -> float:
    stake = races * partners * 100
    return float(payout / stake * 100) if stake else float("nan")


def summarize(
    frame: pd.DataFrame,
    period: str,
    gap_column: str,
    gap_position: str | None = None,
) -> list[dict]:
    rows = []
    for partner_count in PARTNER_COUNTS:
        group = frame[frame["partner_count"] == partner_count].copy()
        group["gap_band"] = pd.cut(
            group[gap_column],
            GAP_EDGES,
            right=False,
            labels=GAP_LABELS,
        )
        for band, band_frame in group.groupby("gap_band", observed=True):
            n = len(band_frame)
            for bet_type in ("馬連", "ワイド"):
                hit_races = int((band_frame[f"{bet_type}_hit_tickets"] > 0).sum())
                hit_tickets = int(band_frame[f"{bet_type}_hit_tickets"].sum())
                rows.append({
                    "period": period,
                    "gap_position": gap_position,
                    "partner_count": partner_count,
                    "bet_type": bet_type,
                    "gap_band": str(band),
                    "races": n,
                    "tickets": n * partner_count,
                    "hit_races": hit_races,
                    "hit_race_pct": hit_races / n * 100,
                    "hit_tickets": hit_tickets,
                    "ticket_hit_pct": hit_tickets / (n * partner_count) * 100,
                    "roi_pct": roi(
                        band_frame[f"{bet_type}_payout"].sum(), n, partner_count
                    ),
                    "mean_gap_pct": band_frame[gap_column].mean(),
                })
    return rows


def threshold_summary(
    frame: pd.DataFrame,
    period: str,
    gap_column: str = "relative_gap_pct",
    gap_position: str | None = None,
) -> list[dict]:
    rows = []
    for partner_count in PARTNER_COUNTS:
        group = frame[frame["partner_count"] == partner_count]
        for threshold in GAP_THRESHOLDS:
            selected = group[group[gap_column] >= threshold]
            n = len(selected)
            for bet_type in ("馬連", "ワイド"):
                hit_races = int((selected[f"{bet_type}_hit_tickets"] > 0).sum())
                rows.append({
                    "period": period,
                    "gap_position": gap_position,
                    "partner_count": partner_count,
                    "bet_type": bet_type,
                    "minimum_relative_gap_pct": threshold,
                    "races": n,
                    "tickets": n * partner_count,
                    "hit_race_pct": hit_races / n * 100 if n else np.nan,
                    "roi_pct": roi(
                        selected[f"{bet_type}_payout"].sum(), n, partner_count
                    ),
                    "mean_gap_pct": selected[gap_column].mean() if n else np.nan,
                })
    return rows


def with_minimum_gap(
    frame: pd.DataFrame, gap_column: str, threshold: int
) -> pd.DataFrame:
    if threshold == 0:
        return frame
    return frame[frame[gap_column] >= threshold]


def walk_forward(
    frame: pd.DataFrame, gap_position: str, gap_column: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    yearly_rows = []
    selected_parts = []
    baseline_parts = []
    for partner_count in PARTNER_COUNTS:
        strategy = frame[frame["partner_count"] == partner_count]
        for bet_type in ("馬連", "ワイド"):
            payout_column = f"{bet_type}_payout"
            for year in TEST_YEARS:
                train = strategy[strategy["year"] < year]
                test = strategy[strategy["year"] == year]
                candidates = []
                for threshold in GAP_THRESHOLDS:
                    candidate = with_minimum_gap(train, gap_column, threshold)
                    if len(candidate) >= MIN_TRAIN_RACES:
                        candidates.append((
                            roi(candidate[payout_column].sum(), len(candidate), partner_count),
                            threshold,
                            candidate,
                        ))
                if not candidates:
                    raise RuntimeError(
                        f"no training threshold for {partner_count} partners, {bet_type}, {year}"
                    )
                train_roi, threshold, chosen_train = max(
                    candidates, key=lambda item: (item[0], -item[1])
                )
                selected = with_minimum_gap(test, gap_column, threshold)
                baseline = test
                yearly_rows.append({
                    "year": year,
                    "gap_position": gap_position,
                    "partner_count": partner_count,
                    "bet_type": bet_type,
                    "selected_minimum_gap_pct": threshold,
                    "train_races": len(chosen_train),
                    "train_roi_pct": train_roi,
                    "test_races": len(selected),
                    "test_tickets": len(selected) * partner_count,
                    "test_roi_pct": roi(
                        selected[payout_column].sum(), len(selected), partner_count
                    ),
                    "baseline_races": len(baseline),
                    "baseline_roi_pct": roi(
                        baseline[payout_column].sum(), len(baseline), partner_count
                    ),
                })
                selected_parts.append(
                    selected.assign(bet_type=bet_type, gap_position=gap_position)
                )
                baseline_parts.append(
                    baseline.assign(bet_type=bet_type, gap_position=gap_position)
                )

    yearly = pd.DataFrame(yearly_rows)
    selected_all = pd.concat(selected_parts, ignore_index=True)
    baseline_all = pd.concat(baseline_parts, ignore_index=True)
    overall_rows = []
    for (position, partner_count, bet_type), group in selected_all.groupby(
        ["gap_position", "partner_count", "bet_type"]
    ):
        payout_column = f"{bet_type}_payout"
        baseline = baseline_all[
            (baseline_all["partner_count"] == partner_count)
            & (baseline_all["bet_type"] == bet_type)
            & (baseline_all["gap_position"] == position)
        ]
        thresholds = yearly[
            (yearly["partner_count"] == partner_count)
            & (yearly["bet_type"] == bet_type)
            & (yearly["gap_position"] == position)
        ]["selected_minimum_gap_pct"]
        overall_rows.append({
            "gap_position": position,
            "partner_count": partner_count,
            "bet_type": bet_type,
            "test_races": len(group),
            "selected_thresholds_by_year": ",".join(map(str, thresholds.tolist())),
            "walk_forward_roi_pct": roi(
                group[payout_column].sum(), len(group), partner_count
            ),
            "all_races_roi_pct": roi(
                baseline[payout_column].sum(), len(baseline), partner_count
            ),
        })
    return yearly, pd.DataFrame(overall_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    observations = build_observations()
    observations["gap_band"] = pd.cut(
        observations["relative_gap_pct"],
        GAP_EDGES,
        right=False,
        labels=GAP_LABELS,
    )
    observations.to_csv(OUT / "race_level.csv", index=False)

    oos = observations[observations["year"].isin(TEST_YEARS)]
    bucket_rows = []
    threshold_rows = []
    for period, frame in (
        ("全期間", observations),
        ("検証期間_2023-2026", oos),
    ):
        for gap_position, gap_column in GAP_FEATURES.items():
            bucket_rows.extend(
                summarize(frame, period, gap_column, gap_position)
            )
            threshold_rows.extend(
                threshold_summary(frame, period, gap_column, gap_position)
            )
    pd.DataFrame(bucket_rows).to_csv(OUT / "gap_buckets.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(OUT / "cumulative_gap_thresholds.csv", index=False)

    yearly_parts = []
    overall_parts = []
    for gap_position, gap_column in GAP_FEATURES.items():
        yearly_part, overall_part = walk_forward(
            observations, gap_position, gap_column
        )
        yearly_parts.append(yearly_part)
        overall_parts.append(overall_part)
    yearly = pd.concat(yearly_parts, ignore_index=True)
    overall = pd.concat(overall_parts, ignore_index=True)
    yearly.to_csv(OUT / "walk_forward_by_year.csv", index=False)
    overall.to_csv(OUT / "walk_forward_overall.csv", index=False)
    print(overall.round(2).to_string(index=False))
    print(
        pd.DataFrame(threshold_rows).query(
            "period == '検証期間_2023-2026' and minimum_relative_gap_pct in [0, 10, 20, 30]"
        ).round(2).to_string(index=False)
    )


if __name__ == "__main__":
    main()
