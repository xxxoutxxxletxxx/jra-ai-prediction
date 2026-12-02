#!/usr/bin/env python3
"""Explore condition-specific Top1-anchor wide-flow ROI with a temporal holdout."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_DECISIONS = ROOT / "reports" / "ranker_model_b_5y_202109_202609_exact115" / "wide_place_thresholds" / "race_decisions.csv"
DEFAULT_DB = ROOT / "data" / "raw" / "race.db"
DEFAULT_OUTPUT = ROOT / "reports" / "ranker_model_b_5y_202109_202609_exact115" / "wide_condition_analysis"
DISCOVERY_END = pd.Timestamp("2024-09-01")
VALIDATION_START = DISCOVERY_END
MIN_DISCOVERY_TICKETS = 100
MIN_DISCOVERY_BET_RACES = 30
MIN_VALIDATION_TICKETS = 50
MIN_VALIDATION_BET_RACES = 20
BOOTSTRAP_REPLICATES = 2000

CLASS_NAMES = {
    "class2": "2勝",
    "class3": "3勝",
    "open": "OP",
    "listed": "リステッド",
    "g1": "G1",
    "g2": "G2",
    "g3": "G3",
}
RACE_KEY_COLUMNS = ["idYear", "idMonthDay", "idJyoCD", "idKaiji", "idNichiji", "idRaceNum"]


def load_race_metadata(db_path: Path) -> pd.DataFrame:
    import sqlite3

    from raceverse.review.classes import class_label
    from src.backtest import JYO_NAMES

    columns = RACE_KEY_COLUMNS + [
        "GradeCD", "JyokenInfoJyokenCD4", "JyokenInfoJyokenCD3",
        "JyokenInfoJyokenCD2", "JyokenInfoJyokenCD1", "JyokenInfoJyokenCD0",
        "TrackCD", "CourseKubunCD", "Kyori",
    ]
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute(
            f"SELECT {', '.join(columns)} FROM NL_RA_RACE "
            "WHERE idYear BETWEEN '2021' AND '2026'"
        ).fetchall()
    metadata = pd.DataFrame(rows, columns=columns)
    metadata["race_id"] = metadata.apply(
        lambda row: "-".join(str(row[column]).strip() for column in RACE_KEY_COLUMNS),
        axis=1,
    )
    metadata["racecourse"] = metadata["idJyoCD"].astype(str).str.zfill(2).map(JYO_NAMES)
    track = pd.to_numeric(metadata["TrackCD"], errors="coerce")
    fallback = metadata["CourseKubunCD"].astype(str).str.strip()
    metadata["surface"] = np.select(
        [track.between(10, 22), track.between(23, 29), track.between(51, 59)],
        ["芝", "ダート", "障害"],
        default=fallback.map({"1": "芝", "2": "ダート", "3": "障害"}).fillna("不明"),
    )
    distance = pd.to_numeric(metadata["Kyori"], errors="coerce")
    metadata["distance_band"] = pd.cut(
        distance,
        bins=[-np.inf, 1400, 1800, 2200, np.inf],
        labels=["短距離(～1400m)", "マイル(1500～1800m)", "中距離(1900～2200m)", "長距離(2300m～)"],
    ).astype("object").fillna("不明")
    class_columns = [f"JyokenInfoJyokenCD{index}" for index in (4, 3, 2, 1, 0)]
    metadata["class_label"] = [
        class_label(
            str(grade or ""),
            tuple(str(value or "").strip().zfill(3) for value in codes),
        )
        for grade, codes in zip(metadata["GradeCD"], metadata[class_columns].itertuples(index=False, name=None))
    ]
    metadata["race_class"] = metadata["class_label"].map(CLASS_NAMES).fillna("クラス不明")
    if metadata["race_id"].duplicated().any():
        duplicates = metadata.loc[metadata["race_id"].duplicated(), "race_id"].head().tolist()
        raise RuntimeError(f"Race metadata contains duplicate race ids: {duplicates}")
    return metadata


def add_condition_columns(decisions: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    frame = decisions.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.merge(
        metadata[["race_id", "race_class", "surface", "distance_band", "racecourse"]],
        on="race_id",
        how="left",
        validate="many_to_one",
    )
    if frame[["race_class", "surface", "distance_band", "racecourse"]].isna().any().any():
        missing = frame.loc[
            frame["race_class"].isna() | frame["surface"].isna()
            | frame["distance_band"].isna() | frame["racecourse"].isna(),
            "race_id",
        ].drop_duplicates().head().tolist()
        raise RuntimeError(f"Condition metadata did not join for some races: {missing}")
    frame["class_surface"] = frame["race_class"] + "・" + frame["surface"]
    frame["surface_distance"] = frame["surface"] + "・" + frame["distance_band"]
    frame["course_surface"] = frame["racecourse"] + "・" + frame["surface"]
    return frame


CONDITION_COLUMNS = [
    "race_class", "surface", "distance_band", "class_surface",
    "surface_distance", "racecourse", "course_surface",
]


def roi_stats(frame: pd.DataFrame) -> dict:
    stake = int(pd.to_numeric(frame["stake_yen"], errors="coerce").fillna(0).sum())
    returned = float(pd.to_numeric(frame["return_yen"], errors="coerce").fillna(0).sum())
    tickets = int(pd.to_numeric(frame["flow_count"], errors="coerce").fillna(0).sum())
    bet = frame[pd.to_numeric(frame["stake_yen"], errors="coerce").fillna(0).gt(0)]
    bet_dates = bet["date"].nunique()
    return {
        "races": int(frame["race_id"].nunique()),
        "bet_races": int(len(bet)),
        "bet_days": int(bet_dates),
        "tickets": tickets,
        "investment_yen": stake,
        "return_yen": returned,
        "profit_yen": returned - stake,
        "roi_pct": 100 * returned / stake if stake else None,
    }


def bootstrap_roi_ci(frame: pd.DataFrame, replicates: int, seed: int) -> tuple[float | None, float | None]:
    wagered = frame[pd.to_numeric(frame["stake_yen"], errors="coerce").fillna(0).gt(0)]
    if wagered.empty:
        return None, None
    daily = wagered.groupby("date", as_index=False)[["stake_yen", "return_yen"]].sum()
    if len(daily) < 20:
        return None, None
    stakes = daily["stake_yen"].to_numpy(dtype=float)
    returns = daily["return_yen"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(daily), size=(replicates, len(daily)))
    sampled_stake = stakes[sampled].sum(axis=1)
    sampled_return = returns[sampled].sum(axis=1)
    roi = sampled_return / sampled_stake * 100
    lower, upper = np.quantile(roi, [0.025, 0.975])
    return float(lower), float(upper)


def summarize_groups(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for column in CONDITION_COLUMNS:
        for value, group in frame.groupby(column, dropna=False, sort=True):
            for threshold, threshold_rows in group.groupby("threshold", sort=False):
                stats = roi_stats(threshold_rows)
                records.append({
                    "condition_type": column,
                    "condition": str(value),
                    "threshold": float(threshold),
                    **stats,
                })
    return pd.DataFrame(records)


def build_candidates(summary: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    discovery = summary[
        summary["races"].gt(0)
        & summary["tickets"].ge(MIN_DISCOVERY_TICKETS)
        & summary["bet_races"].ge(MIN_DISCOVERY_BET_RACES)
        & summary["roi_pct"].gt(100)
    ].copy()
    records = []
    for row in discovery.itertuples(index=False):
        condition_rows = frame[
            frame[row.condition_type].astype(str).eq(row.condition)
            & frame["threshold"].eq(row.threshold)
        ]
        validation = condition_rows[condition_rows["date"].ge(VALIDATION_START)]
        validation_stats = roi_stats(validation)
        lower, upper = (None, None)
        if (
            validation_stats["tickets"] >= MIN_VALIDATION_TICKETS
            and validation_stats["bet_races"] >= MIN_VALIDATION_BET_RACES
        ):
            lower, upper = bootstrap_roi_ci(
                validation,
                BOOTSTRAP_REPLICATES,
                seed=20261130 + int(round(row.threshold * 10)) + len(records),
            )
        records.append({
            "condition_type": row.condition_type,
            "condition": row.condition,
            "threshold": row.threshold,
            "discovery_races": row.races,
            "discovery_bet_races": row.bet_races,
            "discovery_tickets": row.tickets,
            "discovery_roi_pct": row.roi_pct,
            "validation_races": validation_stats["races"],
            "validation_bet_races": validation_stats["bet_races"],
            "validation_bet_days": validation_stats["bet_days"],
            "validation_tickets": validation_stats["tickets"],
            "validation_investment_yen": validation_stats["investment_yen"],
            "validation_return_yen": validation_stats["return_yen"],
            "validation_profit_yen": validation_stats["profit_yen"],
            "validation_roi_pct": validation_stats["roi_pct"],
            "validation_roi_ci95_low_pct": lower,
            "validation_roi_ci95_high_pct": upper,
            "validation_meets_minimum": int(
                validation_stats["tickets"] >= MIN_VALIDATION_TICKETS
                and validation_stats["bet_races"] >= MIN_VALIDATION_BET_RACES
            ),
            "validation_roi_positive": int(
                validation_stats["roi_pct"] is not None
                and validation_stats["roi_pct"] > 100
            ),
            "validation_ci_above_100": int(lower is not None and lower > 100),
        })
    columns = [
        "condition_type", "condition", "threshold", "discovery_races",
        "discovery_bet_races", "discovery_tickets", "discovery_roi_pct",
        "validation_races", "validation_bet_races", "validation_bet_days",
        "validation_tickets", "validation_investment_yen", "validation_return_yen",
        "validation_profit_yen", "validation_roi_pct", "validation_roi_ci95_low_pct",
        "validation_roi_ci95_high_pct", "validation_meets_minimum",
        "validation_roi_positive", "validation_ci_above_100",
    ]
    return pd.DataFrame(records, columns=columns)


def format_roi(value: float | None) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:.2f}%"


def write_report(output: Path, summary: pd.DataFrame, candidates: pd.DataFrame, metadata_match: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "condition_threshold_summary.csv", index=False)
    candidates.to_csv(output / "discovery_positive_candidates.csv", index=False)
    validated = candidates[
        candidates["validation_meets_minimum"].eq(1)
        & candidates["validation_roi_positive"].eq(1)
    ].sort_values(["validation_roi_pct", "validation_tickets"], ascending=[False, False])
    candidates_sorted = candidates.sort_values(
        ["validation_roi_pct", "validation_tickets"], ascending=[False, False], na_position="last"
    )

    lines = [
        "# Top1軸ワイド流し：条件別プラス回収率の検証",
        "",
        "- 元データ: 現行115特徴量Model Bの週次Walk-Forward予測（2勝クラス以上・1着賞金800万円超）。",
        "- 対象期間: 2021-09-01〜2026-08-31。条件メタデータはNL_RA_RACEから結合。",
        "- 買い目・複勝率・公式確定ワイド払戻は[前回の閾値別評価](../wide_place_thresholds/summary.md)と同じ。",
        f"- レース条件の結合成功: {metadata_match:,} / 4,742レース。",
        f"- 探索期間: 2021-09-01〜2024-08-31。検証期間: 2024-09-01〜2026-08-31。",
        f"- 条件区分: クラス、芝/ダート、距離帯、クラス×芝ダート、芝ダート×距離帯、競馬場、競馬場×芝ダート。探索区分は{len(CONDITION_COLUMNS)}種類。",
        f"- 探索時の最低条件: {MIN_DISCOVERY_TICKETS}点かつ{MIN_DISCOVERY_BET_RACES}購入レース。探索期間で回収率100%超の組み合わせを候補化。",
        f"- 検証時の最低条件: {MIN_VALIDATION_TICKETS}点かつ{MIN_VALIDATION_BET_RACES}購入レース。95%区間は購入日の単位で再標本化するbootstrap（{BOOTSTRAP_REPLICATES:,}回）。",
        "- 閾値・条件を探索期間で選び、後半期間で評価。検証期間の候補数が複数あるため、区間は多重比較を補正していない参考値。",
        "",
        f"## 未使用期間でも回収率がプラスだった候補（{len(validated)}件）",
        "",
    ]
    if validated.empty:
        lines.extend([
            "最低購入数を満たし、探索期間でプラスだった条件のうち、検証期間でも回収率が100%を超えたものはありませんでした。",
            "",
        ])
    else:
        lines.extend([
            "| 条件 | 閾値 | 検証購入レース | 点数 | 投資 | 払戻 | 収支 | 回収率 | 95%区間 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in validated.to_dict("records"):
            ci = "—" if pd.isna(row["validation_roi_ci95_low_pct"]) else (
                f"{row['validation_roi_ci95_low_pct']:.1f}–{row['validation_roi_ci95_high_pct']:.1f}%"
            )
            lines.append(
                f"| {row['condition']} | {row['threshold']:.1f}倍 | {row['validation_bet_races']:,} "
                f"| {row['validation_tickets']:,} | {row['validation_investment_yen']:,}円 "
                f"| {row['validation_return_yen']:,.0f}円 | {row['validation_profit_yen']:+,.0f}円 "
                f"| {row['validation_roi_pct']:.2f}% | {ci} |"
            )
        lines.append("")

    lines.extend([
        "## 検証期間の上位候補",
        "",
        "探索期間で条件を選んだ候補について、検証期間の回収率上位を掲載。最低購入数に届かない候補も含むため、件数欄を確認してください。",
        "",
        "| 条件 | 閾値 | 検証購入レース | 点数 | 収支 | 回収率 | 95%区間 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in candidates_sorted.head(15).to_dict("records"):
        ci = "—" if pd.isna(row["validation_roi_ci95_low_pct"]) else (
            f"{row['validation_roi_ci95_low_pct']:.1f}–{row['validation_roi_ci95_high_pct']:.1f}%"
        )
        lines.append(
            f"| {row['condition']} | {row['threshold']:.1f}倍 | {row['validation_bet_races']:,} "
            f"| {row['validation_tickets']:,} | {row['validation_profit_yen']:+,.0f}円 "
            f"| {format_roi(row['validation_roi_pct'])} | {ci} |"
        )
    lines.extend([
        "",
        "## 解釈上の注意",
        "",
        "- 後半期間でプラスでも、条件区分を多数試した探索なので将来も利益が出るとは限らない。",
        "- 95%区間が100%をまたぐ場合、サンプル誤差と区別できる証拠は弱い。区間は候補選別を考慮した多重比較補正ではない。",
        "- 確定払戻を使う事後評価。発走前オッズ変化、購入可能性、資金配分は考慮していない。",
        "- 「複勝率」はRankerの勝率をPlackett–Luce方式で展開した推定値であり、Rankerが直接学習した複勝確率ではない。",
        "",
        "全条件×閾値の結果は `condition_threshold_summary.csv`、探索期間にプラスだった全候補は `discovery_positive_candidates.csv` を参照。",
    ])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(decisions_path: Path, db_path: Path, output: Path) -> None:
    decisions = pd.read_csv(decisions_path)
    metadata = load_race_metadata(db_path)
    frame = add_condition_columns(decisions, metadata)
    if frame["race_id"].nunique() != 4742:
        raise RuntimeError(f"Expected 4,742 source races, got {frame['race_id'].nunique()}")
    if frame["threshold"].nunique() != 10:
        raise RuntimeError(f"Expected 10 thresholds, got {frame['threshold'].nunique()}")
    summary = summarize_groups(frame)
    discovery_summary = summarize_groups(frame[frame["date"].lt(DISCOVERY_END)])
    candidates = build_candidates(discovery_summary, frame)
    write_report(output, summary, candidates, frame["race_id"].nunique())
    validation = frame[frame["date"].ge(VALIDATION_START)]
    discovery = frame[frame["date"].lt(DISCOVERY_END)]
    print(json.dumps({
        "output": str(output),
        "source_races": int(frame["race_id"].nunique()),
        "discovery_races": int(discovery["race_id"].nunique()),
        "validation_races": int(validation["race_id"].nunique()),
        "condition_threshold_rows": len(summary),
        "discovery_positive_candidates": len(candidates),
        "validation_positive_candidates": int(
            candidates["validation_meets_minimum"].eq(1)
            .mul(candidates["validation_roi_positive"].eq(1)).sum()
        ),
        "validation_ci_above_100": int(candidates["validation_ci_above_100"].sum()),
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
