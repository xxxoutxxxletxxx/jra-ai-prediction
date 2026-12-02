"""目的別の能力値(序盤・上がり・距離馬場適性・ペース適性)を全期間で週次walk-forward学習して作る。

総合能力は raceverse_v3_weekly_ranker.py の出力(122特徴LGBMRanker, 週次, 0-1)をそのまま使う。
ここでは同じ週・同じ学習範囲(その週の月曜より前)で、目的の違う4つのLGBMRegressorを学習する。

  early    目的変数 q_early(序盤位置, 0=先頭)           特徴量 122列    スコア = -予測値(大きいほど先行力が高い)
  closing  目的変数 closing_rel(上がり相対, 負=速い)     特徴量 122列    スコア = -予測値(大きいほど上がりが速い)
  apt      目的変数 レース内着順パーセンタイル(1=1着)   特徴量 適性系+基礎能力のみ  スコア = 予測値
  pace     目的変数 レース内標準化した走破性能 x 当該レースのペース偏差(秒, 正=前半が遅い)
           特徴量 122列    スコア = 予測値(大きいほど「前半が遅いレースで好走し、速いレースで凡走する」傾向)

ラベルは学習対象週より前のレース結果だけから作る。各スコアは週ごとのmin-maxで0〜1にする。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from raceverse.adapters.race_data import load_race_data
from raceverse.config import load_config
from raceverse.dataset import _baseline_cache_path
from raceverse.periods import period_range
from scripts import raceverse_v3_furlong_weight_retrain as retrain
from scripts.raceverse_v3_weekly_ranker import END, EVAL_START, FEATURE_SET, HISTORY_START, minmax_01
from src.ranker_walk_forward_backtest import encode_train_test

CONFIG = ROOT / "configs/raceverse_weekly.yaml"
WEEKLY_OVERALL = ROOT / "reports/raceverse/weekly_ranker_122_scaled01/ability_weekly_122_scaled01.parquet"
APT_FEATURES = [
    "rv_dist_apt", "rv_dist_apt_n", "v3_going_apt", "v3_going_n", "v3_going_se",
    "current_distance", "last1_distance", "field_size",
    "v3_apt_f2", "v3_apt_f3", "v3_apt_f4", "v3_apt_f5p", "v3_apt_decel", "v3_apt_ev", "v3_apt_ev_se",
    "rv_base_ability", "rv_observed_skill", "rv_base_uncertainty", "rv_effective_races",
]
# name: (target column, use all features, sign applied to the prediction)
TARGETS = {
    "early": ("y_early", True, -1.0),
    "closing": ("y_closing", True, -1.0),
    "apt": ("y_apt", False, 1.0),
    "pace": ("y_pace", True, 1.0),
}
MODEL_PARAMS = dict(n_estimators=150, learning_rate=0.05, num_leaves=15, max_depth=5, min_child_samples=150,
                    reg_lambda=5.0, colsample_bytree=0.6, subsample=0.8, subsample_freq=1, random_state=42,
                    n_jobs=2, verbosity=-1)


def build_labels() -> pd.DataFrame:
    """race_id・horse_id単位の目的変数。結果(着順・時計・位置取り)から作るので、学習では過去週のものだけを使う。"""
    cfg = load_config(CONFIG)
    data = load_race_data(min_year=cfg.data_min_year)
    races, runs = data.races, data.runs
    baseline = pd.read_parquet(_baseline_cache_path(cfg, races))
    races = races.assign(early_ref=baseline["early_ref"].to_numpy())
    races["pace_delta"] = races["early_split_sec"] - races["early_ref"]
    frame = runs[["race_id", "horse_id", "finish", "time_sec", "q_early", "closing_rel"]].merge(
        races[["race_id", "pace_delta"]], on="race_id", how="left")
    finished = frame["finish"].gt(0) & frame["time_sec"].notna()
    t = frame["time_sec"].where(finished)
    by_race = t.groupby(frame["race_id"])
    z_time = (t - by_race.transform("mean")) / by_race.transform("std").replace(0, np.nan)
    pct = 1.0 - (frame["finish"] - 1.0) / (frame.groupby("race_id")["finish"].transform("max") - 1.0).replace(0, np.nan)
    labels = pd.DataFrame({
        "race_id": frame["race_id"].astype(str), "horse_id": frame["horse_id"].astype(str),
        "y_early": frame["q_early"],
        "y_closing": frame["closing_rel"],
        "y_apt": pct.where(frame["finish"].gt(0)),
        "y_pace": (-z_time).clip(-3, 3) * frame["pace_delta"],
    })
    return labels


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str], target: str) -> np.ndarray:
    train = train[train[target].notna()]
    lo, hi = train[target].quantile([0.005, 0.995])
    train_x, test_x = encode_train_test(train, test, features)
    model = LGBMRegressor(**MODEL_PARAMS)
    model.fit(train_x, train[target].clip(lo, hi).to_numpy())
    return model.predict(test_x)


def score_week(frame: pd.DataFrame, week: pd.Timestamp, all_features: list[str]):
    evaluation = frame[frame["date"].ge(week) & frame["date"].lt(week + pd.Timedelta(days=7))]
    if evaluation.empty:
        return None
    train = frame[frame["date"] < week]
    table = pd.DataFrame({
        "race_id": evaluation["race_id"].astype(str).to_numpy(),
        "horse_id": evaluation["horse_id"].astype(str).to_numpy(),
    })
    log = {"week_start": week.strftime("%Y-%m-%d")}
    for name, (target, use_all, sign) in TARGETS.items():
        features = all_features if use_all else [f for f in APT_FEATURES if f in all_features]
        raw = sign * fit_predict(train, evaluation, features, target)
        scaled, lo, hi = minmax_01(raw)
        table[f"ability_{name}"] = scaled
        table[f"raw_{name}"] = raw
        log[f"{name}_train_rows"] = int(train[target].notna().sum())
    return table, log


def run(out_dir: Path, workers: int, max_weeks: int | None) -> None:
    started = time.time()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"出力先が空ではありません。既存ファイルを保護するため中止します: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    eligible, frame, features, _, _ = retrain.build_eligible_frame(FEATURE_SET)
    frame = frame[frame["date"] < END]
    frame = frame.assign(race_id=frame["race_id"].astype(str), horse_id=frame["horse_id"].astype(str))
    labels = build_labels()
    frame = frame.merge(labels, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    weeks = period_range(HISTORY_START, END, "week")
    if max_weeks:
        weeks = weeks[-max_weeks:]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda w: score_week(frame, w, features), weeks))
    parts = [r[0] for r in results if r is not None]
    logs = [r[1] for r in results if r is not None]
    extras = pd.concat(parts, ignore_index=True)

    overall = pd.read_parquet(WEEKLY_OVERALL)
    overall = overall.assign(race_id=overall["race_id"].astype(str), horse_id=overall["horse_id"].astype(str))
    table = overall.merge(extras, on=["race_id", "horse_id"], how="inner" if max_weeks else "left", validate="one_to_one")
    if not max_weeks:
        if table[[c for c in table.columns if c.startswith("ability_")]].isna().any().any():
            raise RuntimeError("能力値に欠損があります")
        if len(table) != len(overall):
            raise RuntimeError("週次総合能力テーブルと行数が一致しません")
    ability_columns = [c for c in table.columns if c.startswith("ability_")]
    if not table[ability_columns].apply(lambda s: s.between(0, 1).all()).all():
        raise RuntimeError("能力値が0〜1の範囲外です")
    table_path = out_dir / "ability_weekly_multi_scaled01.parquet"
    table.to_parquet(table_path, index=False)
    pd.DataFrame(logs).to_csv(out_dir / "weekly_training_log.csv", index=False)
    corr = table[ability_columns].corr()
    corr.to_csv(out_dir / "ability_correlation.csv")
    manifest = {
        "experiment": "multi-ability weekly walk-forward (overall + early + closing + apt + pace)",
        "ability_columns": ability_columns,
        "targets": {k: {"target": v[0], "all_122_features": v[1], "sign": v[2]} for k, v in TARGETS.items()},
        "apt_features": [f for f in APT_FEATURES if f in features],
        "model_params": MODEL_PARAMS,
        "history_start": str(HISTORY_START.date()),
        "evaluation_window": [str(EVAL_START.date()), str(END.date())],
        "weeks": len(logs), "rows": len(table), "races": int(table["race_id"].nunique()),
        "scaling": "per-week min-max of each raw score over all horses scored that week",
        "labels": "built only from results of weeks before the scored week (train = date < week start)",
        "overall_source_sha256": hashlib.sha256(WEEKLY_OVERALL.read_bytes()).hexdigest(),
        "ability_table_sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
        "runtime_sec": time.time() - started,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Completed {len(logs)} weeks, {len(table)} rows: {table_path}", flush=True)
    print(corr.round(3).to_string(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="目的別の能力値を全期間で週次学習し0〜1に正規化する")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/raceverse/weekly_multi_ability_scaled01")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-weeks", type=int, default=None, help="動作確認用: 末尾のN週だけ実行")
    args = parser.parse_args()
    run(args.out, args.workers, args.max_weeks)


if __name__ == "__main__":
    main()
