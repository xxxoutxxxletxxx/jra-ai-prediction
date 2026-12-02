"""A/B予測を生成する(月次walk-forward)。 例:
  python scripts/inner_outer_ab_run.py --tag exploration --start 2021-09-01 --end 2026-09-01
  python scripts/inner_outer_ab_run.py --tag holdout --start 2026-09-01 --end 2026-11-01   # 判定基準を固定した後にだけ実行する
既存の予測は上書きしない(`--rerun` を付けない限りスキップ)。
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from raceverse.inner_outer.ab_harness import all_configs, build_frame, config_features, run_config  # noqa: E402
from src.ranker_walk_forward_backtest import month_starts  # noqa: E402

OUT = ROOT / "reports" / "inner_outer_ab" / "predictions"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True, help="排他的な終了日")
    parser.add_argument("--configs", nargs="*", default=all_configs())
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    frame, base = build_frame(end)
    print(f"frame: {len(frame)} rows, {frame['race_id'].nunique()} races (class2+), base features {len(base)}", flush=True)
    months = month_starts(start, end)
    for name in args.configs:
        path = OUT / args.tag / f"{name}.parquet"
        if path.exists() and not args.rerun:
            print(f"{name}: exists, skipped", flush=True)
            continue
        run_config(frame, config_features(name, base), months, path)


if __name__ == "__main__":
    main()
