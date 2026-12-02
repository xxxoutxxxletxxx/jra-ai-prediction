"""回顧事実(run_facts)とas-of特徴量を作ってキャッシュ(data/cache/inner_outer/)に保存する。 python scripts/inner_outer_build_features.py"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from raceverse.inner_outer import run_facts as rf  # noqa: E402
from raceverse.inner_outer.asof_features import build_asof_features  # noqa: E402


def main() -> None:
    runs, status, bias, meta = rf.build_run_facts()
    rf.OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_parquet(rf.OUT_DIR / "run_facts.parquet")
    status.to_parquet(rf.OUT_DIR / "race_status.parquet")
    bias.to_parquet(rf.OUT_DIR / "day_bias.parquet")
    (rf.OUT_DIR / "run_facts_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    asof = build_asof_features(runs)
    asof.to_parquet(rf.OUT_DIR / "asof_features.parquet")
    print(f"run_facts {runs.shape}, asof {asof.shape}, {meta}")


if __name__ == "__main__":
    main()
