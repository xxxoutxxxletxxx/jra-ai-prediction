"""ドボン特徴の構築。 例:
  python -m raceverse.dobon.build --end 2026-12-01                      # A/Bテスト用(確定済みの全走)
  python -m raceverse.dobon.build --end 2026-12-01 --upcoming-from 2026-11-28   # 出馬表つき(本番予測用)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from raceverse.config import DEFAULT_DB
from raceverse.dobon.bias import bias_features
from raceverse.dobon.data import load_runs, load_workouts
from raceverse.dobon.groups import ALL_FEATURES
from raceverse.dobon.history import add_relative_finish, history_features
from raceverse.dobon.workouts import workout_features

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache" / "dobon"


def features_path(end: pd.Timestamp) -> Path:
    return CACHE_DIR / f"dobon_features_{pd.Timestamp(end):%Y%m%d}.parquet"


def build_features(db_path: Path = DEFAULT_DB, upcoming_from: Optional[pd.Timestamp] = None, figures: Optional[pd.DataFrame] = None,
                   end: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """(race_id, horse_id) ごとの全ドボン特徴。`end`(排他的)を渡すとそれ以降のレースを除く(A/Bテストの打ち切り用)。

    figures: 回顧の時計指数(race_id, horse_id, absolute_speed_figure)。無ければ持ちタイム特徴は欠損。
    """
    runs = load_runs(Path(db_path), upcoming_from=upcoming_from)
    if end is not None:
        runs = runs[runs["date"] < pd.Timestamp(end)].reset_index(drop=True)
    slope, wood = load_workouts(Path(db_path))
    prepared = add_relative_finish(runs)
    parts = [workout_features(runs, slope, wood), history_features(runs, figures), bias_features(prepared)]
    out = pd.concat([runs[["race_id", "horse_id"]]] + parts, axis=1)
    missing = [c for c in ALL_FEATURES if c not in out.columns]
    if missing:
        raise RuntimeError(f"dobon features missing columns: {missing}")
    if out.duplicated(["race_id", "horse_id"]).any():
        raise RuntimeError("dobon features contain duplicate race_id/horse_id pairs")
    out = out[["race_id", "horse_id"] + ALL_FEATURES]
    out[ALL_FEATURES] = out[ALL_FEATURES].astype(np.float32)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", required=True, help="排他的な終了日")
    parser.add_argument("--upcoming-from", default=None)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    end = pd.Timestamp(args.end)
    figures = None
    figures_file = CACHE_DIR / f"review_figures_{end:%Y%m%d}.parquet"
    if figures_file.exists():
        figures = pd.read_parquet(figures_file)
    else:
        print(f"WARNING: {figures_file} がありません。持ちタイム特徴は欠損になります", flush=True)
    started = time.time()
    frame = build_features(args.db, pd.Timestamp(args.upcoming_from) if args.upcoming_from else None, figures, end)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = features_path(end)
    frame.to_parquet(path, index=False)
    print(f"{path}: {len(frame)} rows, {len(ALL_FEATURES)} features ({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
