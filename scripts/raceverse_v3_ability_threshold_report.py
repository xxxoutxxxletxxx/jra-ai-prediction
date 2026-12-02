"""能力閾値つき学習(raceverse_v3_ability_threshold_train)の結果を、1勝クラス除外の基準モデルと同じレース集合で比べる。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import raceverse_v3_low_rank_zero as low_rank
from scripts import raceverse_v3_odds_calibration as calibration

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "reports/raceverse_v3/ability_threshold_train_20261120"
BASELINE = ROOT / "reports/raceverse_v3/exclude_class1_20261120/predictions.parquet"
COLUMNS = ["race_id", "date", "horse_id", "class_label", "prediction_rank", "ranker_win_probability", "target", "win_payout",
           "win_odds", "popularity"]
P_BANDS = [-1, 1e-9, .02, .05, .1, .15, .2, .3, .4, .6, 1.01]
WINDOW = (pd.Timestamp("2021-09-01"), pd.Timestamp("2026-09-01"))
MODE_LABELS = {"baseline": "基準(能力閾値なし)", "train_filter": "A: 閾値未満を学習から外し0%", "feature_floor": "B: 能力特徴量を閾値未満0に置換",
               "feature_floor_all": "B2: 能力系23特徴量すべてを閾値未満0に置換"}


def load_variants() -> dict[str, pd.DataFrame]:
    baseline = pd.read_parquet(BASELINE, columns=COLUMNS)
    baseline["date"] = pd.to_datetime(baseline["date"])
    baseline = baseline[baseline["class_label"] != "class1"].copy()
    variants = {"baseline": baseline}
    for folder in sorted(BASE_DIR.glob("*_0.*")):
        mode, theta = folder.name.rsplit("_", 1)
        frame = pd.read_parquet(folder / "predictions.parquet", columns=COLUMNS)
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame[frame["date"].ge(WINDOW[0]) & frame["date"].lt(WINDOW[1])]
        variants[f"{mode}|{theta}"] = frame
    return variants


def p_band_ece(frame: pd.DataFrame) -> float:
    grouped = frame.assign(band=pd.cut(frame["ranker_win_probability"], P_BANDS, right=False)).groupby("band", observed=True).agg(
        n=("target", "size"), p=("ranker_win_probability", "mean"), y=("target", "mean"))
    return float((grouped["n"] * (grouped["p"] - grouped["y"]).abs()).sum() / grouped["n"].sum() * 100)


def top1_diff(top: pd.DataFrame, base_top: pd.DataFrame, reps: int = 3000, seed: int = 0) -> tuple[float, float, float]:
    joined = base_top[["win_payout", "date"]].join(top["win_payout"].rename("v"), how="inner")
    dates = joined["date"].to_numpy()
    unique = pd.unique(dates)
    by_date = {d: np.flatnonzero(dates == d) for d in unique}
    base, variant = joined["win_payout"].to_numpy(), joined["v"].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        idx = np.concatenate([by_date[unique[i]] for i in rng.integers(0, len(unique), len(unique))])
        diffs.append((variant[idx].sum() - base[idx].sum()) / (len(idx) * 100) * 100)
    return float(np.mean(diffs)), *[float(v) for v in np.percentile(diffs, [2.5, 97.5])]


def main() -> None:
    variants = load_variants()
    base_top = variants["baseline"].sort_values(["race_id", "prediction_rank"]).drop_duplicates("race_id").set_index("race_id")
    rows, odds_tables = [], []
    for name, frame in variants.items():
        frame = frame.copy()
        mode, theta = (name.split("|") + [""])[:2]
        top = frame.sort_values(["race_id", "prediction_rank"]).drop_duplicates("race_id").set_index("race_id")
        evaluation = low_rank.evaluate(frame, "ranker_win_probability")
        picks = calibration.pick_max_ev(frame, "ranker_win_probability")
        max_ev = calibration.summarise(picks)
        diff = top1_diff(top, base_top) if name != "baseline" else (0.0, 0.0, 0.0)
        rows.append({
            "variant": MODE_LABELS[mode] + (f" θ={theta}" if theta else ""), "mode": mode, "theta": theta,
            "races": frame["race_id"].nunique(),
            "zero_horse_pct": float((frame["ranker_win_probability"] == 0).mean() * 100),
            "top1_hit_pct": float(top["target"].mean() * 100), "top1_pred_pct": float(top["ranker_win_probability"].mean() * 100),
            "top1_roi_pct": float(top["win_payout"].sum() / (len(top) * 100) * 100),
            "top1_roi_diff_vs_base_pt": diff[0], "top1_roi_diff_lo": diff[1], "top1_roi_diff_hi": diff[2],
            "brier_x1000": evaluation["brier_x1000"], "winner_logloss_clip1e-3": evaluation["winner_logloss_clip1e-3"],
            "winner_zero_pct": evaluation["winner_zero_pct"], "ece_odds_band_pct": evaluation["ece_odds_band_pct"],
            "ece_p_band_pct": p_band_ece(frame),
            "max_ev_bets": max_ev["bets"], "max_ev_hit_pct": max_ev["hit_rate_pct"], "max_ev_roi_pct": max_ev["roi_pct"],
            "max_ev_se_pt": max_ev["se_pt"], "max_ev_100plus_pct": float((picks["win_odds"] >= 100).mean() * 100),
        })
        odds_tables.append(calibration.calibration_by_odds(frame, "ranker_win_probability").assign(variant=rows[-1]["variant"]))
    summary = pd.DataFrame(rows)
    summary.to_csv(BASE_DIR / "comparison.csv", index=False)
    pd.concat(odds_tables).to_csv(BASE_DIR / "calibration_by_odds.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    print(summary.drop(columns=["mode", "theta"]).to_string(index=False))


if __name__ == "__main__":
    main()
