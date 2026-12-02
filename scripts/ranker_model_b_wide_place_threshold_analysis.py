#!/usr/bin/env python3
"""Evaluate Top1-anchor wide-flow strategies using Plackett-Luce place probabilities."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = ROOT / "reports" / "ranker_model_b_5y_202109_202609_exact115" / "walk_forward_predictions.parquet"
DEFAULT_DB = ROOT / "data" / "raw" / "race.db"
DEFAULT_OUTPUT = ROOT / "reports" / "ranker_model_b_5y_202109_202609_exact115" / "wide_place_thresholds"
RACE_KEY_COLUMNS = ["idYear", "idMonthDay", "idJyoCD", "idKaiji", "idNichiji", "idRaceNum"]


def plackett_luce_place_probabilities(win_probabilities: np.ndarray, slots: int) -> np.ndarray:
    """Return each runner's probability of finishing in the first `slots` positions."""
    p = np.asarray(win_probabilities, dtype=float)
    if p.ndim != 1 or len(p) < 2:
        raise ValueError("At least two runner win probabilities are required")
    if not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError("Win probabilities must be finite, non-negative, and have positive sum")
    p = p / p.sum()
    slots = min(max(int(slots), 0), len(p))
    if slots == 0:
        return np.zeros(len(p), dtype=float)

    place = p.copy()
    if slots >= 2:
        second = np.zeros(len(p), dtype=float)
        for first in range(len(p)):
            remainder = 1.0 - p[first]
            if remainder <= 0:
                continue
            contribution = p[first] * p / remainder
            contribution[first] = 0.0
            second += contribution
        place += second

    if slots >= 3:
        third = np.zeros(len(p), dtype=float)
        for first in range(len(p)):
            after_first = 1.0 - p[first]
            if after_first <= 0:
                continue
            for second_runner in range(len(p)):
                if second_runner == first:
                    continue
                after_second = after_first - p[second_runner]
                if after_second <= 0:
                    continue
                contribution = (
                    p[first] * p[second_runner] / after_first
                    * p / after_second
                )
                contribution[first] = 0.0
                contribution[second_runner] = 0.0
                third += contribution
        place += third

    if not np.isclose(place.sum(), slots, atol=1e-9):
        raise RuntimeError(f"Plackett-Luce place probabilities sum to {place.sum()}, expected {slots}")
    return place


def place_slots(field_size: int) -> int:
    if field_size >= 8:
        return 3
    if field_size >= 5:
        return 2
    return 0


def load_wide_payouts(db_path: Path) -> dict[str, dict[str, float | str]]:
    columns = RACE_KEY_COLUMNS + [
        f"PayWide{index}{suffix}"
        for index in range(7)
        for suffix in ("Kumi", "Pay")
    ]
    with sqlite3.connect(db_path) as connection:
        available = {row[1] for row in connection.execute("PRAGMA table_info(NL_HR_PAY)")}
        missing = [column for column in columns if column not in available]
        if missing:
            raise RuntimeError(f"Wide payout columns are missing from NL_HR_PAY: {missing}")
        values = connection.execute(f"SELECT {', '.join(columns)} FROM NL_HR_PAY").fetchall()
    payouts = {}
    for record in values:
        row = dict(zip(columns, record))
        race_id = "-".join(str(row[column]).strip() for column in RACE_KEY_COLUMNS)
        payouts[race_id] = {
            key: row[key]
            for key in columns[len(RACE_KEY_COLUMNS):]
        }
    return payouts


def wide_payout(payout_row: dict[str, float | str] | None, horse_a: int, horse_b: int) -> float:
    if not payout_row or horse_a <= 0 or horse_b <= 0:
        return 0.0
    target = f"{min(horse_a, horse_b):02d}{max(horse_a, horse_b):02d}"
    for index in range(7):
        combination = str(payout_row.get(f"PayWide{index}Kumi") or "").strip().zfill(4)
        if combination == target:
            try:
                return float(payout_row.get(f"PayWide{index}Pay") or 0)
            except (TypeError, ValueError):
                return 0.0
    return 0.0


def ratio(upper: float, lower: float) -> float:
    if lower <= 0:
        return math.inf if upper > 0 else 1.0
    return upper / lower


def choose_flow(rows: list[dict], threshold: float) -> tuple[list[dict], str, float | None]:
    if len(rows) < 2:
        return [], "field_too_small", None
    top_ratio = ratio(rows[0]["place_probability"], rows[1]["place_probability"])
    if top_ratio >= threshold:
        return [], "anchor_gap", top_ratio

    for index in range(1, len(rows) - 1):
        gap_ratio = ratio(rows[index]["place_probability"], rows[index + 1]["place_probability"])
        if gap_ratio >= threshold:
            flow = rows[1:index + 1]
            if len(flow) >= 6:
                return [], "six_or_more_opponents", gap_ratio
            return flow, "gap_found", gap_ratio
    return [], "no_gap", None


def summarize_threshold(rows: list[dict], threshold: float) -> tuple[dict, list[dict]]:
    wagered = []
    decisions = []
    skip_counts: dict[str, int] = {}
    for race in rows:
        flow, status, boundary_ratio = choose_flow(race["runners"], threshold)
        skip_counts[status] = skip_counts.get(status, 0) + 1
        returns = [
            wide_payout(race["payout"], race["anchor"]["umaban"], opponent["umaban"])
            for opponent in flow
        ]
        stake = 100 * len(flow)
        returned = sum(returns)
        if flow:
            wagered.append({
                "race_id": race["race_id"],
                "ticket_count": len(flow),
                "stake_yen": stake,
                "return_yen": returned,
                "hit_tickets": sum(value > 0 for value in returns),
                "hit_race": int(returned > 0),
            })
        decisions.append({
            "threshold": threshold,
            "date": race["date"],
            "race_id": race["race_id"],
            "anchor_horse": race["anchor"]["horse_name"],
            "anchor_umaban": race["anchor"]["umaban"],
            "anchor_place_probability": race["anchor"]["place_probability"],
            "rank2_horse": race["runners"][1]["horse_name"] if len(race["runners"]) > 1 else "",
            "rank2_umaban": race["runners"][1]["umaban"] if len(race["runners"]) > 1 else "",
            "rank2_place_probability": race["runners"][1]["place_probability"] if len(race["runners"]) > 1 else "",
            "anchor_ratio_1_2": ratio(
                race["runners"][0]["place_probability"],
                race["runners"][1]["place_probability"],
            ) if len(race["runners"]) > 1 else "",
            "flow_horses": "/".join(row["horse_name"] for row in flow),
            "flow_umaban": "/".join(str(row["umaban"]) for row in flow),
            "flow_count": len(flow),
            "boundary_ratio": boundary_ratio if boundary_ratio is not None else "",
            "decision": status,
            "stake_yen": stake,
            "return_yen": returned,
            "winning_tickets": sum(value > 0 for value in returns),
        })

    tickets = sum(row["ticket_count"] for row in wagered)
    stake = sum(row["stake_yen"] for row in wagered)
    returned = sum(row["return_yen"] for row in wagered)
    hit_tickets = sum(row["hit_tickets"] for row in wagered)
    hit_races = sum(row["hit_race"] for row in wagered)
    summary = {
        "threshold": threshold,
        "races": len(rows),
        "bet_races": len(wagered),
        "bet_coverage_pct": 100 * len(wagered) / len(rows) if rows else 0.0,
        "tickets": tickets,
        "investment_yen": stake,
        "return_yen": returned,
        "profit_yen": returned - stake,
        "roi_pct": 100 * returned / stake if stake else None,
        "hit_races": hit_races,
        "hit_race_rate_pct": 100 * hit_races / len(wagered) if wagered else None,
        "winning_tickets": hit_tickets,
        "ticket_hit_rate_pct": 100 * hit_tickets / tickets if tickets else None,
        "average_tickets_per_bet_race": tickets / len(wagered) if wagered else None,
        "skip_anchor_gap": skip_counts.get("anchor_gap", 0),
        "skip_six_or_more_opponents": skip_counts.get("six_or_more_opponents", 0),
        "skip_no_gap": skip_counts.get("no_gap", 0),
        "skip_field_too_small": skip_counts.get("field_too_small", 0),
    }
    return summary, decisions


def prepare_races(predictions_path: Path, payout_map: dict[str, dict]) -> list[dict]:
    frame = pd.read_parquet(predictions_path)
    needed = {
        "date", "race_id", "horse_id", "horse_name", "actual_rank", "umaban",
        "ranker_win_probability", "prediction_rank",
    }
    missing = sorted(needed - set(frame.columns))
    if missing:
        raise RuntimeError(f"Prediction data is missing columns: {missing}")
    frame["date"] = pd.to_datetime(frame["date"])
    if frame.duplicated(["race_id", "horse_id"]).any():
        raise RuntimeError("Predictions contain duplicate runners within a race")

    races = []
    for race_id, group in frame.groupby("race_id", sort=False):
        group = group.sort_values("prediction_rank", kind="stable")
        probabilities = pd.to_numeric(group["ranker_win_probability"], errors="coerce").to_numpy(float)
        if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1.0, atol=1e-8):
            raise RuntimeError(f"Win probabilities are invalid or do not sum to one: {race_id}")
        slots = place_slots(len(group))
        if slots == 0:
            continue
        places = plackett_luce_place_probabilities(probabilities, slots)
        runners = []
        for position, (_, row) in enumerate(group.iterrows()):
            runners.append({
                "horse_id": str(row["horse_id"]),
                "horse_name": str(row["horse_name"]),
                "umaban": int(row["umaban"]),
                "prediction_rank": int(row["prediction_rank"]),
                "win_probability": float(probabilities[position]),
                "place_probability": float(places[position]),
            })
        if any(
            runners[index]["place_probability"] + 1e-12 < runners[index + 1]["place_probability"]
            for index in range(len(runners) - 1)
        ):
            raise RuntimeError(f"Place probability order diverges from Model B rank: {race_id}")
        races.append({
            "race_id": str(race_id),
            "date": group["date"].iloc[0].strftime("%Y-%m-%d"),
            "runners": runners,
            "anchor": runners[0],
            "payout": payout_map.get(str(race_id)),
        })
    return races


def write_report(output: Path, summaries: list[dict], source: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(output / "threshold_summary.csv", index=False)
    lines = [
        "# 現行115特徴量Model B：複勝率差を使ったワイド流し検証",
        "",
        f"- 予測元: `{source.relative_to(ROOT)}`",
        "- 期間: 2021-09-01〜2026-08-31、2勝クラス以上・1着賞金800万円超",
        "- 予測は現行115特徴量Rankerの週次Walk-Forward出力。対象レースごとに勝率合計が1であることを確認。",
        "- 勝率からPlackett–Luce方式で着順を展開し、各馬の複勝対象着順確率を算出。8頭以上は3着以内、5〜7頭は2着以内、4頭以下は対象外。",
        "- 複勝率の順位を上位から比較。1位/2位が閾値以上なら購入見送り。そうでなければ最初に閾値以上となる隣接差の直前まで、1位を軸にワイドを1点100円で流す。",
        "- 例: 2位/3位の差なら2位への1点、3位/4位の差なら2位・3位への2点。流し先6頭以上は見送り。上位8頭までに差が現れない場合も見送り。",
        "- 公式確定ワイド払戻（NL_HR_PAY）を使用。回収率は購入したワイド点数×100円に対する値で、買わなかったレースの投資・払戻は0円。",
        "- 複勝率はRanker自身が直接出した確率ではなく、Rankerの勝率をPlackett–Luceモデルの強さパラメータとして用いた推定値。",
        "",
        "| 閾値 | 購入レース | 購入率 | 点数 | 投資 | 払戻 | 収支 | 回収率 | 的中レース率 | 平均点数/購入レース |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        roi = f"{row['roi_pct']:.2f}%" if row["roi_pct"] is not None else "—"
        hit_rate = f"{row['hit_race_rate_pct']:.2f}%" if row["hit_race_rate_pct"] is not None else "—"
        avg_tickets = f"{row['average_tickets_per_bet_race']:.2f}" if row["average_tickets_per_bet_race"] is not None else "—"
        lines.append(
            f"| {row['threshold']:.1f}倍 | {row['bet_races']:,} | {row['bet_coverage_pct']:.1f}% "
            f"| {row['tickets']:,} | {row['investment_yen']:,}円 | {row['return_yen']:,.0f}円 "
            f"| {row['profit_yen']:+,.0f}円 | {roi} | {hit_rate} | {avg_tickets} |"
        )
    lines.extend(["", "## 見送り内訳", "", "| 閾値 | 1位が突出 | 流し先6頭以上 | 上位に閾値差なし | 頭数不足 |", "|---:|---:|---:|---:|---:|"])
    for row in summaries:
        lines.append(
            f"| {row['threshold']:.1f}倍 | {row['skip_anchor_gap']:,} | "
            f"{row['skip_six_or_more_opponents']:,} | {row['skip_no_gap']:,} | "
            f"{row['skip_field_too_small']:,} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(predictions_path: Path, db_path: Path, output: Path) -> None:
    payouts = load_wide_payouts(db_path)
    races = prepare_races(predictions_path, payouts)
    thresholds = [round(value / 10, 1) for value in range(20, 10, -1)]
    summaries = []
    all_decisions = []
    for threshold in thresholds:
        summary, decisions = summarize_threshold(races, threshold)
        summaries.append(summary)
        all_decisions.extend(decisions)
    write_report(output, summaries, predictions_path)
    pd.DataFrame(all_decisions).to_csv(output / "race_decisions.csv", index=False)
    (output / "method.json").write_text(json.dumps({
        "place_probability": "Plackett-Luce top-k probability derived from calibrated Ranker win probabilities",
        "place_slots": {"8_or_more": 3, "5_to_7": 2, "below_5": 0},
        "thresholds": thresholds,
        "flow": "Skip if rank1/rank2 place-probability ratio >= threshold; otherwise flow rank1 to all horses before first qualifying adjacent gap; skip if 6+ opponents; skip if no qualifying gap in the top 8.",
        "wide_ticket_cost_yen": 100,
        "payout_source": "NL_HR_PAY PayWide0..6",
        "eligible_races": len(races),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.predictions, args.db, args.out)


if __name__ == "__main__":
    main()
