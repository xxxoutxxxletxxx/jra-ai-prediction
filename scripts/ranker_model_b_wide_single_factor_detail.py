#!/usr/bin/env python3
"""Break down the fixed-threshold wide strategy by exact distance, venue, and going."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.ranker_model_b_wide_condition_analysis import (
    BOOTSTRAP_REPLICATES,
    DISCOVERY_END,
    MIN_VALIDATION_BET_RACES,
    MIN_VALIDATION_TICKETS,
    bootstrap_roi_ci,
    roi_stats,
)

DEFAULT_DECISIONS = ROOT / "reports" / "ranker_model_b_5y_202109_202609_exact115" / "wide_place_thresholds" / "race_decisions.csv"
DEFAULT_DB = ROOT / "data" / "raw" / "race.db"
DEFAULT_OUTPUT = ROOT / "reports" / "ranker_model_b_5y_202109_202609_exact115" / "wide_single_factor_detail"
RACE_KEY_COLUMNS = ["idYear", "idMonthDay", "idJyoCD", "idKaiji", "idNichiji", "idRaceNum"]
GOING_NAMES = {"1": "良", "2": "稍重", "3": "重", "4": "不良"}


def load_metadata(db_path: Path) -> pd.DataFrame:
    import sqlite3

    from src.backtest import JYO_NAMES

    columns = RACE_KEY_COLUMNS + [
        "Kyori", "TrackCD", "CourseKubunCD",
        "TenkoBabaSibaBabaCD", "TenkoBabaDirtBabaCD",
    ]
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute(
            f"SELECT {', '.join(columns)} FROM NL_RA_RACE "
            "WHERE idYear BETWEEN '2021' AND '2026'"
        ).fetchall()
    frame = pd.DataFrame(rows, columns=columns)
    frame["race_id"] = frame.apply(
        lambda row: "-".join(str(row[column]).strip() for column in RACE_KEY_COLUMNS),
        axis=1,
    )
    if frame["race_id"].duplicated().any():
        raise RuntimeError("Race metadata contains duplicate race ids")

    frame["racecourse"] = frame["idJyoCD"].astype(str).str.zfill(2).map(JYO_NAMES)
    track = pd.to_numeric(frame["TrackCD"], errors="coerce")
    fallback = frame["CourseKubunCD"].astype(str).str.strip()
    frame["surface"] = np.select(
        [track.between(10, 22), track.between(23, 29), track.between(51, 59)],
        ["芝", "ダート", "障害"],
        default=fallback.map({"1": "芝", "2": "ダート", "3": "障害"}).fillna("不明"),
    )
    frame["distance_m"] = pd.to_numeric(frame["Kyori"], errors="coerce").astype("Int64")
    turf_state = frame["TenkoBabaSibaBabaCD"].astype(str).str.strip().str.lstrip("0")
    dirt_state = frame["TenkoBabaDirtBabaCD"].astype(str).str.strip().str.lstrip("0")
    frame["going"] = np.where(frame["surface"].eq("芝"), turf_state, dirt_state)
    frame["going"] = pd.Series(frame["going"], index=frame.index).map(GOING_NAMES).fillna("不明")
    frame["turf_going"] = frame["going"].where(frame["surface"].eq("芝"))
    frame["dirt_going"] = frame["going"].where(frame["surface"].eq("ダート"))
    return frame[[
        "race_id", "distance_m", "racecourse", "surface", "going",
        "turf_going", "dirt_going",
    ]]


def attach_metadata(decisions: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    frame = decisions.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.merge(metadata, on="race_id", how="left", validate="many_to_one")
    if frame[["distance_m", "racecourse", "going"]].isna().any().any():
        missing = frame.loc[
            frame["distance_m"].isna() | frame["racecourse"].isna() | frame["going"].isna(),
            "race_id",
        ].drop_duplicates().head().tolist()
        raise RuntimeError(f"Could not attach race conditions: {missing}")
    return frame


def choose_discovery_threshold(decisions: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    discovery = decisions[decisions["date"].lt(DISCOVERY_END)]
    rows = []
    for threshold, group in discovery.groupby("threshold", sort=False):
        rows.append({"threshold": float(threshold), **roi_stats(group)})
    table = pd.DataFrame(rows).sort_values(["roi_pct", "threshold"], ascending=[False, False])
    return float(table.iloc[0]["threshold"]), table


def factor_summary(frame: pd.DataFrame, column: str, label: str, threshold: float) -> pd.DataFrame:
    selected = frame[frame["threshold"].eq(threshold)].copy()
    records = []
    for value, group in selected.groupby(column, dropna=False, sort=True):
        record = {"factor": label, "value": str(value)}
        for period, period_rows in (
            ("discovery", group[group["date"].lt(DISCOVERY_END)]),
            ("validation", group[group["date"].ge(DISCOVERY_END)]),
            ("full", group),
        ):
            stats = roi_stats(period_rows)
            for name, result in stats.items():
                record[f"{period}_{name}"] = result
        validation = group[group["date"].ge(DISCOVERY_END)]
        validation_stats = roi_stats(validation)
        lower = upper = None
        if (
            validation_stats["bet_races"] >= MIN_VALIDATION_BET_RACES
            and validation_stats["tickets"] >= MIN_VALIDATION_TICKETS
        ):
            lower, upper = bootstrap_roi_ci(
                validation,
                BOOTSTRAP_REPLICATES,
                seed=20261130 + int(round(threshold * 10)) + len(records),
            )
        record["validation_roi_ci95_low_pct"] = lower
        record["validation_roi_ci95_high_pct"] = upper
        record["validation_minimum_met"] = int(
            validation_stats["bet_races"] >= MIN_VALIDATION_BET_RACES
            and validation_stats["tickets"] >= MIN_VALIDATION_TICKETS
        )
        record["validation_positive"] = int(
            validation_stats["roi_pct"] is not None and validation_stats["roi_pct"] > 100
        )
        record["validation_ci_above_100"] = int(lower is not None and lower > 100)
        records.append(record)
    return pd.DataFrame(records)


def pct(value) -> str:
    return "—" if pd.isna(value) else f"{value:.2f}%"


def money(value) -> str:
    return "—" if pd.isna(value) else f"{value:,.0f}円"


def append_factor_table(lines: list[str], title: str, data: pd.DataFrame) -> None:
    lines.extend([
        f"## {title}",
        "",
        "| 条件 | 後半購入レース | 点数 | 投資 | 払戻 | 収支 | 後半回収率 | 95%区間 | 5年購入レース | 5年点数 | 5年回収率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in data.sort_values("value").to_dict("records"):
        lower, upper = row["validation_roi_ci95_low_pct"], row["validation_roi_ci95_high_pct"]
        ci = "—" if pd.isna(lower) or pd.isna(upper) else f"{lower:.1f}〜{upper:.1f}%"
        lines.append(
            f"| {row['value']} | {row['validation_bet_races']:,} | "
            f"{row['validation_tickets']:,} | {money(row['validation_investment_yen'])} "
            f"| {money(row['validation_return_yen'])} | {money(row['validation_profit_yen'])} "
            f"| {pct(row['validation_roi_pct'])} | {ci} | {row['full_bet_races']:,} "
            f"| {row['full_tickets']:,} | {pct(row['full_roi_pct'])} |"
        )
    lines.append("")


def write_report(output: Path, tables: dict[str, pd.DataFrame], threshold: float, discovery_table: pd.DataFrame) -> None:
    output.mkdir(parents=True, exist_ok=True)
    all_rows = pd.concat(tables.values(), ignore_index=True)
    all_rows.to_csv(output / "single_factor_results.csv", index=False)
    discovery_table.to_csv(output / "threshold_selection_discovery.csv", index=False)

    validation_positive = all_rows[
        all_rows["validation_minimum_met"].eq(1) & all_rows["validation_positive"].eq(1)
    ]
    lines = [
        "# Top1軸ワイド流し：距離・競馬場・馬場状態別",
        "",
        "- 元予測: 現行115特徴量Model Bの週次Walk-Forward（2勝クラス以上・1着賞金800万円超）。",
        "- 対象: 2021-09-01〜2026-08-31。前半（2021-09〜2024-08）で閾値を全体選択し、後半（2024-09〜2026-08）で検証。",
        f"- 固定した閾値: {threshold:.1f}倍（前半全体で最も高い回収率だった閾値）。後半データを見て条件ごとに閾値を選び直していない。",
        "- 買い目・複勝率推定・払戻データは[閾値別評価](../wide_place_thresholds/summary.md)と同じ。",
        "- 距離は距離メートルの完全一致、競馬場はJRA開催場ごと、馬場状態は芝・ダートそれぞれの実際の馬場状態コード（良/稍重/重/不良）で集計。",
        "- 後半の最低購入数: 20購入レースかつ50点。95%区間は購入日単位のbootstrap（2,000回）。",
        "- 95%区間は各水準ごとの未補正区間で、距離・競馬場・馬場状態の多数比較を補正していない。",
        "",
        f"## 要約",
        "",
        f"- 後半期間で最低購入数を満たし、回収率100%超だった水準は{len(validation_positive)}件。",
        f"- そのうち95%区間の下限が100%を超えた水準は{int(all_rows['validation_ci_above_100'].sum())}件。",
        "- したがって、後半で数字上プラスになった水準があっても、安定してプラスと判断できる条件が見つかったとは限らない。",
        "",
    ]
    append_factor_table(lines, "距離（メートル完全一致）", tables["distance_m"])
    append_factor_table(lines, "競馬場", tables["racecourse"])
    append_factor_table(lines, "馬場状態（芝/ダート別に集計）", tables["going_surface"])
    lines.extend([
        "## 読み方",
        "",
        "- 後半回収率は探索に使っていない期間の結果。5年回収率は前半と後半の合算であり、戦略選択後の数字としては楽観的になり得る。",
        "- 少額・少数レースでは高回収率が偶然出やすい。購入レース数、点数、投資額、95%区間を合わせて確認する。",
        "- 95%区間が100%をまたぐ場合、100%超の成績が偶然でないとは言えない。さらに区間は多重比較補正をしていない。",
        "- 確定払戻を使った事後検証であり、発走前オッズや実購入可能性は含まない。",
        "",
        "全数値は `single_factor_results.csv`、閾値選択の前半成績は `threshold_selection_discovery.csv` を参照。",
    ])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(decisions_path: Path, db_path: Path, output: Path) -> None:
    decisions = pd.read_csv(decisions_path)
    decisions["date"] = pd.to_datetime(decisions["date"])
    if decisions["race_id"].nunique() != 4742:
        raise RuntimeError(f"Expected 4,742 races; got {decisions['race_id'].nunique()}")
    threshold, discovery_table = choose_discovery_threshold(decisions)
    frame = attach_metadata(decisions, load_metadata(db_path))
    dimensions = {
        "distance_m": ("distance_m", "距離"),
        "racecourse": ("racecourse", "競馬場"),
    }
    fixed = frame[frame["threshold"].eq(threshold)]
    turf_going = factor_summary(
        fixed[fixed["surface"].eq("芝")], "turf_going", "芝状態", threshold
    )
    turf_going["value"] = "芝・" + turf_going["value"]
    dirt_going = factor_summary(
        fixed[fixed["surface"].eq("ダート")], "dirt_going", "ダート状態", threshold
    )
    dirt_going["value"] = "ダート・" + dirt_going["value"]
    tables = {
        "distance_m": factor_summary(fixed, *dimensions["distance_m"], threshold),
        "racecourse": factor_summary(fixed, *dimensions["racecourse"], threshold),
        "going_surface": pd.concat([turf_going, dirt_going], ignore_index=True),
    }
    write_report(output, tables, threshold, discovery_table)
    positive = pd.concat(tables.values(), ignore_index=True)
    positive = positive[
        positive["validation_minimum_met"].eq(1) & positive["validation_positive"].eq(1)
    ]
    print(json.dumps({
        "output": str(output),
        "selected_threshold_from_discovery": threshold,
        "validation_positive_levels": len(positive),
        "validation_ci_above_100": int(positive["validation_ci_above_100"].sum()),
        "categories": {key: len(value) for key, value in tables.items()},
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=Path, default=DEFAULT_DECISIONS)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.decisions, args.db, args.out)


if __name__ == "__main__":
    main()
