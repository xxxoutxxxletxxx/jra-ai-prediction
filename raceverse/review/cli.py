"""python -m raceverse.review {audit,build,report,horse,horse-db}"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from raceverse.config import DEFAULT_DB
from raceverse.review import FEATURE_VERSION
from raceverse.review.store import DEFAULT_REVIEW_DB


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="raceverse.review")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="既存race.db(読み取り専用)")
    parser.add_argument("--out-db", default=str(DEFAULT_REVIEW_DB), help="回顧テーブルの出力先(別ファイル)")
    parser.add_argument("--min-year", type=int, default=2015)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit", help="データ監査 docs/review_data_audit.md を生成")
    build = sub.add_parser("build", help="全レースの回顧テーブルを構築")
    build.add_argument("--first-figure-month", default="2016-01-01", help="時計指数を出す最初の月(それ以前は学習期間)")
    build.add_argument("--snapshot-as-of", default=None, help="馬プロファイルのスナップショット日(既定: 最終開催翌日)")
    report = sub.add_parser("report", help="レース回顧レポートを出力")
    report.add_argument("race_id")
    horse = sub.add_parser("horse", help="馬の回顧JSON")
    horse.add_argument("race_id")
    horse.add_argument("horse_id")
    db = sub.add_parser("horse-db", help="馬の能力データベース(review_horse_ability_db)の検索・上位・カード・CSV出力")
    db_sub = db.add_subparsers(dest="horse_db_command", required=True)
    for name in ("top", "search", "card", "export"):
        item = db_sub.add_parser(name)
        item.add_argument("--as-of", default=None, help="時点(既定: DBにある最新)")
        if name == "top":
            item.add_argument("--limit", type=int, default=30)
            item.add_argument("--all-horses", action="store_true", help="現役(365日以内に出走)に限らない")
            item.add_argument("--min-runs", type=int, default=3)
            item.add_argument("--sex", choices=["牡", "牝", "セン"])
            item.add_argument("--distance-band", choices=["sprint", "mile", "middle", "long"], help="その距離区分の履歴がある馬だけ")
        elif name == "search":
            item.add_argument("query", help="馬名(部分一致)または horse_id")
            item.add_argument("--limit", type=int, default=20)
        elif name == "card":
            item.add_argument("horse_id")
        else:
            item.add_argument("--csv", default=str(Path(__file__).resolve().parents[2] / "data" / "output" / "horse_ability_db.csv"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "audit":
        from raceverse.review.adapters import load_review_data
        from raceverse.review.audit import write_audit
        print(write_audit(load_review_data(Path(args.db), args.min_year), db_path=Path(args.db)))
    elif args.command == "build":
        from raceverse.review.pipeline import run_build
        counts = run_build(Path(args.db), args.min_year, Path(args.out_db), args.first_figure_month, args.snapshot_as_of)
        print(json.dumps(counts, ensure_ascii=False, indent=2))
    elif args.command == "report":
        from raceverse.review.report import render_race_report
        print(render_race_report(args.race_id, Path(args.out_db), FEATURE_VERSION))
    elif args.command == "horse":
        from raceverse.review.report import horse_review
        print(json.dumps(horse_review(args.horse_id, args.race_id, Path(args.out_db)), ensure_ascii=False, indent=2, default=str))
    elif args.command == "horse-db":
        from raceverse.review import horse_db
        out_db = Path(args.out_db)
        if args.horse_db_command == "top":
            print(horse_db.top_horses(out_db, args.as_of, args.limit, not args.all_horses, args.min_runs, args.sex, args.distance_band).to_string(index=False))
        elif args.horse_db_command == "search":
            frame = horse_db.search_horses(args.query, out_db, args.as_of, args.limit)
            print(frame[["horse_id", "horse_name", "sex", "latest_age", "n_runs", "last_race_date", "base_ability_w55_seconds",
                         "ability_percentile", "best_distance_band", "best_going_group"]].to_string(index=False))
        elif args.horse_db_command == "card":
            print(json.dumps(horse_db.horse_card(args.horse_id, out_db, args.as_of), ensure_ascii=False, indent=2, default=str))
        else:
            import sqlite3
            as_of = args.as_of or horse_db.latest_as_of(out_db)
            connection = sqlite3.connect(f"file:{out_db}?mode=ro", uri=True)
            try:
                frame = pd.read_sql_query("SELECT * FROM review_horse_ability_db WHERE as_of_date=? ORDER BY base_ability_w55_seconds DESC", connection, params=(as_of,))
            finally:
                connection.close()
            Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(args.csv, index=False, encoding="utf-8-sig")
            print(f"{len(frame)} horses (as_of {as_of}) -> {args.csv}")


if __name__ == "__main__":
    main()
