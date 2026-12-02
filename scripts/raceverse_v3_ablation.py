"""RACEVERSE 回顧v3 の同条件 walk-forward ablation(Ranker)。

既存の `scripts/review_phase4_ablation.py` と同じ除外条件(賞金>800万・着順あり・オッズあり)・窓(2021-09〜2026-08, 月次再学習・温度校正)で、
特徴量だけを段階的に変える。既に保存済みの A(現行86特徴)・B(+review_v2本番列)の予測は `data/cache/review/phase4/` のものを再利用する。

  B   baseline + review_v2(馬場適性を除く本番列)                  既存
  C   B + 馬場4区分適性(v3_going_*)
  CX  C + 地方・海外チャネル(v3_base_ability_ext 等)
  D   C + Formation(枠・位置取り: fm_*)
  E   D + ハロン戦適性(v3_apt_* / 事前のハロン戦確率)
  EX  E + 地方・海外チャネル

馬場: 学習は各走の実際の馬場の特徴で行う。評価は (a) 確定馬場を指定した条件付き予測 `scenario=0`、(b) 馬場4シナリオ(1〜4)それぞれ、の両方を保存する。
(a) は「馬場を正しく指定できた場合の条件付き評価」であり、本番想定の精度ではない。

  python scripts/raceverse_v3_ablation.py --arms C D E [--start 2021-09-01] [--months 60] [--rerun]
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from raceverse.review.features import ALL_COLUMNS, PRODUCTION_COLUMNS, build_pre_race_features  # noqa: E402
from raceverse.v3.build import DEFAULT_OUT as V3_DIR, load_features  # noqa: E402
from raceverse.v3.data import load_review_tables  # noqa: E402
from raceverse.v3.going import select_scenario  # noqa: E402
from raceverse.v3.live import EXTERNAL_COLUMNS  # noqa: E402
from src.backtest import RANKER_MARGIN_CORRECTION_FEATURES  # noqa: E402
from src.ranker_walk_forward_backtest import CALIBRATION_MONTHS, TEST_END, forecast_ranker, load_frame, month_starts  # noqa: E402

PREDICTION_DIR = V3_DIR / "ablation"
GOING4 = ["v3_going_apt", "v3_going_n", "v3_going_se"]
EXT = list(EXTERNAL_COLUMNS)
FORM = ["fm_pos_exp", "fm_pos_sd", "fm_pref", "fm_pos_shift", "fm_back_prob", "fm_inside_squeeze_prob", "fm_outside_stuck_prob",
        "fm_push", "fm_pos_load", "fm_first_turn_m", "fm_front_share", "fm_turf_start", "fm_turf_start_m", "fm_turf_gate_x", "fm_gp"]
FURL = ["v3_apt_f2", "v3_apt_f3", "v3_apt_f4", "v3_apt_f5p", "v3_apt_decel", "v3_apt_ev", "v3_apt_ev_se", "v3_p_decel", "v3_exp_furlongs"]
SCENARIO_COLUMNS = {"v3_apt_ev": "v3_apt_ev_s{g}", "v3_apt_ev_se": "v3_apt_ev_se_s{g}", "v3_p_decel": "v3_p_decel_s{g}",
                    "v3_exp_furlongs": "v3_exp_furlongs_s{g}"}


def arm_features(base: list[str]) -> dict[str, list[str]]:
    b = base + list(PRODUCTION_COLUMNS)
    c = b + GOING4
    d = c + FORM
    e = d + FURL
    return {"B": b, "C": c, "CX": c + EXT, "D": d, "E": e, "EX": e + EXT}


def _race_going() -> pd.DataFrame:
    _, race, _ = load_review_tables()
    return race[["race_id", "going"]].rename(columns={"going": "going_actual"})


def build_frame(base_features: list[str]) -> tuple[pd.DataFrame, list[str]]:
    frame, base_features = load_frame(base_features)
    frame = frame.merge(build_pre_race_features(columns=ALL_COLUMNS), on=["race_id", "horse_id"], how="left")
    frame = frame.merge(load_features(V3_DIR), on=["race_id", "horse_id"], how="left")
    frame = frame.merge(_race_going(), on="race_id", how="left")
    selected = select_scenario(frame, frame["going_actual"])
    for column in selected.columns:
        frame[column] = selected[column].to_numpy()
    return frame, base_features


def scenario_frame(evaluation: pd.DataFrame, g: int) -> pd.DataFrame:
    """馬場シナリオ g の特徴に差し替えた評価用コピー。race_id に接尾辞を付けて別レース扱いにする(softmaxを混ぜない)。"""
    copy = evaluation.copy()
    for name in ("apt", "n", "se"):
        copy[f"v3_going_{name}"] = copy[f"v3_going_{name}_s{g}"]
    for target, pattern in SCENARIO_COLUMNS.items():
        copy[target] = copy[pattern.format(g=g)]
    copy["scenario"] = g
    copy["race_id_orig"] = copy["race_id"]
    copy["race_id"] = copy["race_id"].astype(str) + f"|s{g}"
    return copy


def depends_on_scenario(features: list[str]) -> bool:
    return any(f in features for f in GOING4 + list(SCENARIO_COLUMNS))


def monthly_walk_forward_scenarios(frame: pd.DataFrame, features: list[str], months: list[pd.Timestamp], with_scenarios: bool) -> pd.DataFrame:
    parts = []
    for month in months:
        end = month + pd.DateOffset(months=1)
        evaluation = frame[(frame["date"] >= month) & (frame["date"] < end)]
        pieces = [evaluation.assign(scenario=0, race_id_orig=evaluation["race_id"])]
        if with_scenarios:
            pieces += [scenario_frame(evaluation, g) for g in (1, 2, 3, 4)]
        stacked = pd.concat(pieces, ignore_index=True)
        predictions, _ = forecast_ranker(frame, stacked, features, month, CALIBRATION_MONTHS, "monthly_walk_forward")
        parts.append(predictions)
        print(f"  {month:%Y-%m} done", flush=True)
    result = pd.concat(parts, ignore_index=True)
    result["race_id"] = result["race_id_orig"]
    return result.drop(columns=["race_id_orig"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2021-09-01")
    parser.add_argument("--months", type=int, default=60)
    parser.add_argument("--arms", nargs="+", default=["C", "D", "E"])
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    frame, base = build_frame(list(RANKER_MARGIN_CORRECTION_FEATURES))
    arms = arm_features(base)
    months = month_starts(pd.Timestamp(args.start), TEST_END)[:args.months]
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["race_id", "date", "horse_id", "umaban", "target", "actual_rank", "odds", "win_payout", "scenario", "ranker_score",
            "ranker_win_probability", "prediction_rank", "field_size", "going_actual"]
    for name in args.arms:
        path = PREDICTION_DIR / f"predictions_{name}.parquet"
        if path.exists() and not args.rerun:
            print(f"{name}: cached {path}")
            continue
        features = arms[name]
        start = time.time()
        print(f"{name}: {len(features)} features", flush=True)
        predictions = monthly_walk_forward_scenarios(frame, features, months, depends_on_scenario(features))
        predictions[[c for c in keep if c in predictions.columns]].to_parquet(path)
        print(f"{name}: done in {time.time() - start:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
