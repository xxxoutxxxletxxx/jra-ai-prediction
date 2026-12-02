"""モデル勝率のオッズ帯ごとの歪み(大穴の過大評価・人気馬の過小評価)を補正し、補正後の勝率で買い方を評価する。

- 補正は検証年Yより前のデータだけで推定し、Y年に当てる(2023〜2026年)。
- 補正後勝率 = モデル勝率 × (オッズ帯ごとの 実勝ち数 / 予測勝ち数) を、レース内で合計1に正規化。
- 期待値 = 勝率 × 確定単勝オッズ。確定オッズを使う事後分析で、購入時に再現できる成績ではない。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import raceverse_v3_bet_selection as selection

OUT = selection.ROOT / "reports/raceverse_v3/odds_calibration_20261120"
TEST_YEARS = selection.TEST_YEARS
ODDS_BINS = [0, 2, 3, 5, 10, 20, 50, 100, np.inf]
ZERO_ODDS = 100.0
EV_THRESHOLDS = [1.0, 1.1, 1.2, 1.5, 2.0]
EV_BANDS = [0, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, np.inf]
CLIP = 1e-4
VARIANTS = {
    "model": "モデル勝率そのまま",
    "zero100": f"オッズ{ZERO_ODDS:.0f}倍以上を0%",
    "band": "オッズ帯補正",
    "band_zero100": f"オッズ帯補正 + {ZERO_ODDS:.0f}倍以上を0%",
}


def odds_band(odds: pd.Series) -> pd.Series:
    return pd.cut(odds, ODDS_BINS, right=False)


def fit_factors(train: pd.DataFrame) -> pd.Series:
    grouped = train.groupby(odds_band(train["win_odds"]), observed=False)
    return grouped["target"].sum() / grouped["ranker_win_probability"].sum()


def normalise(values: pd.Series, race_id: pd.Series) -> pd.Series:
    return values / values.groupby(race_id).transform("sum")


def add_variants(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    test = test.copy()
    factors = fit_factors(train)
    band = odds_band(test["win_odds"])
    corrected = test["ranker_win_probability"] * band.map(factors).astype(float)
    long_shot = test["win_odds"] >= ZERO_ODDS
    test["p_model"] = test["ranker_win_probability"]
    test["p_zero100"] = normalise(test["ranker_win_probability"].where(~long_shot, 0.0), test["race_id"])
    test["p_band"] = normalise(corrected, test["race_id"])
    test["p_band_zero100"] = normalise(corrected.where(~long_shot, 0.0), test["race_id"])
    return test


def evaluated_frame(runners: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for year in TEST_YEARS:
        parts.append(add_variants(runners[runners["year"] < year], runners[runners["year"] == year]))
    return pd.concat(parts)


def winner_logloss(frame: pd.DataFrame, column: str) -> float:
    winners = frame[frame["target"] == 1]
    counts = winners.groupby("race_id").size()
    winners = winners[winners["race_id"].isin(counts[counts == 1].index)]
    return float(-np.log(winners[column].clip(CLIP)).mean())


def pick_max_ev(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    scored = frame.assign(ev=frame[column] * frame["win_odds"], p_pick=frame[column])
    return scored.loc[scored.groupby("race_id")["ev"].idxmax()]


def summarise(picks: pd.DataFrame) -> dict:
    n = len(picks)
    return {"bets": n, "hits": int(picks["target"].sum()), "hit_rate_pct": picks["target"].mean() * 100 if n else np.nan,
            "mean_p_pct": picks["p_pick"].mean() * 100 if n else np.nan, "mean_odds": picks["win_odds"].mean() if n else np.nan,
            "roi_pct": picks["win_payout"].sum() / (n * 100) * 100 if n else np.nan,
            "se_pt": (picks["win_payout"] / 100).std() / np.sqrt(n) * 100 if n > 1 else np.nan}


def calibration_by_odds(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = frame.groupby(odds_band(frame["win_odds"]), observed=True)
    out = grouped.agg(horses=("target", "size"), wins=("target", "sum"), predicted_pct=(column, "mean"), actual_pct=("target", "mean"))
    out[["predicted_pct", "actual_pct"]] *= 100
    return out.reset_index(names="odds_band")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runners, top = selection.load()
    runners = runners.join(top[["クラス", "芝ダ距離", "頭数帯", "競馬場", "year"]], on="race_id")
    frame = evaluated_frame(runners)
    races = frame["race_id"].nunique()
    result = {"test_races": races, "test_years": TEST_YEARS}

    summary_rows, calib, bands, thresholds = [], [], [], []
    picks_by_variant = {}
    for key, label in VARIANTS.items():
        column = f"p_{key}"
        picks = pick_max_ev(frame, column)
        picks_by_variant[key] = picks
        summary_rows.append({"variant": key, "label": label, "winner_logloss": winner_logloss(frame, column),
                     "top1_roi_pct": summarise(frame.loc[frame.groupby("race_id")[column].idxmax()].assign(p_pick=lambda d: d[column]))["roi_pct"],
                     "picked_odds_100plus_share_pct": (picks["win_odds"] >= 100).mean() * 100, **summarise(picks)})
        calib.append(calibration_by_odds(frame, column).assign(variant=key))
        banded = picks.assign(ev_band=pd.cut(picks["ev"], EV_BANDS, right=False))
        for band, group in banded.groupby("ev_band", observed=True):
            bands.append({"variant": key, "ev_band": str(band), **summarise(group)})
        for threshold in EV_THRESHOLDS:
            thresholds.append({"variant": key, "rule": f"最大EV & EV>={threshold}", **summarise(picks[picks["ev"] >= threshold])})
    pd.DataFrame(summary_rows).to_csv(OUT / "variants_summary.csv", index=False)
    pd.concat(calib).to_csv(OUT / "calibration_by_odds.csv", index=False)
    pd.DataFrame(bands).to_csv(OUT / "max_ev_by_ev_band.csv", index=False)
    pd.DataFrame(thresholds).to_csv(OUT / "max_ev_by_threshold.csv", index=False)

    for key in ("band", "band_zero100"):
        picks = picks_by_variant[key]
        for dimension in ["クラス", "芝ダ距離", "頭数帯", "競馬場", "year"]:
            rows = [{"dimension": dimension, "condition": value, **summarise(group)} for value, group in picks.groupby(dimension)]
            pd.DataFrame(rows).to_csv(OUT / f"max_ev_by_{dimension}_{key}.csv", index=False)
    factors = {}
    for year in TEST_YEARS:
        factors[year] = fit_factors(runners[runners["year"] < year]).round(3).rename(str).to_dict()
    result["factors"] = factors
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    print(pd.DataFrame(summary_rows).drop(columns=["label"]).to_string(index=False))
    print(json.dumps(factors, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
