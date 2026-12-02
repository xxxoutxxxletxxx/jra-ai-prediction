"""予想前の能力値(rv_base_ability)のレース内相対位置に閾値を入れて学習し、勝率の当たり具合と回収率を比べる。

相対位置 u: レース内で能力が最も高い馬 = 1.0、最も低い馬 = 0(同値は平均順位)。予想前に分かる値だけで決まる。
- 方式A(train_filter): u < 閾値 の馬を学習・温度校正の行から外し、予測でも0%にする(候補馬だけで学習・予測)。
- 方式B(feature_floor): 能力値の特徴量(rv_base_ability, v3_base_ability_ext)を、u >= 閾値 なら u、未満なら0に置き換えて学習する。馬は残す。
1勝クラスは学習・評価から除外する(既定の方針)。月次expanding-window・直前3か月で温度校正。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import raceverse_v3_furlong_weight_retrain as retrain
from src.ranker_walk_forward_backtest import CALIBRATION_MONTHS, forecast_ranker, month_starts

OUT = ROOT / "reports/raceverse_v3/ability_threshold_train_20261120"
BASELINE = ROOT / "reports/raceverse_v3/exclude_class1_20261120/predictions.parquet"
ABILITY_FEATURES = ["rv_base_ability", "v3_base_ability_ext"]
# 馬自身の能力・走破レベルを表す特徴量(交互作用・位置取り・脚質の能力は含めない)
ABILITY_FAMILY = [
    "last1_adjusted_performance", "last2_adjusted_performance", "last3_adjusted_performance",
    "best_adjusted_performance_last3", "mean_adjusted_performance_last3", "weighted_adjusted_performance_last3",
    "hidden_strength_last1", "hidden_strength_last3", "max_hidden_strength_last3",
    "last1_class_matched_adjusted_performance", "last2_class_matched_adjusted_performance",
    "last3_class_matched_adjusted_performance", "mean_class_matched_adjusted_performance_last3",
    "rv_base_ability", "rv_observed_skill", "rv_last1_abs_fig", "rv_last2_abs_fig", "rv_last3_abs_fig",
    "rv_best3_abs_fig", "rv_mean3_abs_fig", "rv_last1_rel_fig", "rv_last1_speed_z", "v3_base_ability_ext",
]
KEEP_COLUMNS = ["race_id", "date", "horse_id", "class_label", "racecourse", "surface", "field_size", "prediction_rank",
                "ranker_win_probability", "target", "win_payout", "win_odds", "popularity", "ability_rel", "contender"]
START, END = retrain.START, retrain.END


def relative_position(frame: pd.DataFrame) -> pd.Series:
    """レース内の能力順位を 1位=1.0、最下位=0 に換算する。"""
    ability = frame["rv_base_ability"]
    rank = ability.groupby(frame["race_id"]).rank(method="average", ascending=True)
    size = ability.groupby(frame["race_id"]).transform("count")
    relative = (rank - 1) / (size - 1).clip(lower=1)
    return relative.where(ability.notna())


def floor_family(frame: pd.DataFrame, features: list[str], theta: float) -> list[str]:
    """能力系特徴量それぞれを、レース内の相対位置(0〜1)に換算し、theta未満は0に置き換える。

    向き(大きいほど強いか)は、評価期間より前のデータでの相対位置と勝ち馬の相関の符号で決める。
    """
    masked = []
    before = frame["date"] < START
    for name in ABILITY_FAMILY:
        if name not in features:
            continue
        values = pd.to_numeric(frame[name], errors="coerce")
        rank = values.groupby(frame["race_id"]).rank(method="average", ascending=True)
        size = values.groupby(frame["race_id"]).transform("count")
        relative = (rank - 1) / (size - 1).clip(lower=1)
        relative = relative.where(values.notna())
        if relative[before].corr(frame.loc[before, "target"]) < 0:
            relative = 1.0 - relative
        frame[name] = relative.where(relative >= theta, 0.0).where(values.notna())
        masked.append(name)
    return masked


def run(mode: str, theta: float, out_dir: Path) -> None:
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    _, frame, features, _, _ = retrain.build_eligible_frame("base")
    frame = frame[frame["class_label"] != "class1"].copy()
    frame["ability_rel"] = relative_position(frame)
    unknown = frame["ability_rel"].isna()
    print(f"能力不明の馬(閾値で外さず元のまま残す): {int(unknown.sum())} / {len(frame)}", flush=True)
    frame["contender"] = (frame["ability_rel"] >= theta) | unknown
    if "win_odds" not in frame:
        frame["win_odds"] = frame["odds"] / 10.0

    if mode == "feature_floor":
        for name in ABILITY_FEATURES:
            frame[name] = frame["ability_rel"].where(frame["contender"], 0.0)
        train_frame = frame
    elif mode == "feature_floor_all":
        masked = floor_family(frame, features, theta)
        print(f"置換した能力系特徴量 {len(masked)}個: {masked}", flush=True)
        train_frame = frame
    elif mode == "train_filter":
        train_frame = frame[frame["contender"]]
    else:
        raise ValueError(mode)

    parts, logs = [], []
    for month in month_starts(START, END):
        window = frame["date"].ge(month) & frame["date"].lt(month + pd.DateOffset(months=1))
        evaluation = frame[window]
        if mode == "train_filter":
            evaluation = evaluation[evaluation["contender"]]
        if evaluation.empty:
            continue
        predictions, metadata = forecast_ranker(
            train_frame, evaluation.copy(), features, month, CALIBRATION_MONTHS, f"ability_{mode}_{theta}"
        )
        parts.append(predictions)
        logs.append({"month": month.strftime("%Y-%m"), "train_races": metadata["train_races"],
                     "train_horses": metadata["train_horses"], "temperature": metadata["temperature"]})
        print(f"{month:%Y-%m} train_horses={metadata['train_horses']} eval={len(evaluation)}", flush=True)

    predictions = pd.concat(parts, ignore_index=True)
    if mode == "train_filter":
        evaluated = set(zip(predictions["race_id"], predictions["horse_id"]))
        in_window = frame["date"].ge(START) & frame["date"].lt(END)
        rest = frame[in_window & pd.Series([(r, h) not in evaluated for r, h in zip(frame["race_id"], frame["horse_id"])],
                                           index=frame.index)].copy()
        rest["ranker_win_probability"] = 0.0
        rest["prediction_rank"] = 99
        predictions = pd.concat([predictions, rest], ignore_index=True)
    predictions["win_odds"] = predictions["odds"] / 10.0
    predictions["contender"] = (predictions["ability_rel"] >= theta) | predictions["ability_rel"].isna()
    races = predictions["race_id"].nunique()
    predictions[KEEP_COLUMNS].to_parquet(out_dir / "predictions.parquet", index=False)
    pd.DataFrame(logs).to_csv(out_dir / "monthly_log.csv", index=False)
    (out_dir / "metadata.json").write_text(json.dumps({"mode": mode, "theta": theta, "races": races,
                                                       "runtime_sec": time.time() - started}, indent=2), encoding="utf-8")
    print(f"done {mode} {theta}: races={races} {time.time() - started:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train_filter", "feature_floor", "feature_floor_all"], required=True)
    parser.add_argument("--thetas", default="0.3,0.5,0.7,0.8")
    args = parser.parse_args()
    for theta in [float(v) for v in args.thetas.split(",")]:
        run(args.mode, theta, OUT / f"{args.mode}_{theta:g}")


if __name__ == "__main__":
    main()
