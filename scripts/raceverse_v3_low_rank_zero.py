"""モデルが下位に評価した馬の勝率を0%にし(レース内で再正規化)、閾値を過去データで選んで翌年に当てる。

- 勝率の作り方にオッズは使わない(順位・勝率の大きさだけで0%にする)。
- 閾値の選択基準: 全出走馬を確定オッズ帯で区切ったときの 予測勝率と実際の勝率のずれ(ECE、馬数で加重した絶対差)。選択は検証年より前のデータだけで行う。
- 評価: 校正(オッズ帯別)、Brier、勝ち馬が0%になる割合、期待値最大の馬を買った場合の回収率。
  期待値 = 勝率 × 確定単勝オッズ(事後分析で、購入時に再現できる成績ではない)。
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts import raceverse_v3_bet_selection as selection
from scripts import raceverse_v3_odds_calibration as calibration

OUT = selection.ROOT / "reports/raceverse_v3/low_rank_zero_20261120"
TEST_YEARS = selection.TEST_YEARS
P_FLOORS = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10]
RANK_CUTS = [10, 8, 6, 5, 4, 3]
RELATIVE_CUTS = [0.1, 0.2, 0.3, 0.4]
CANDIDATES = (
    [("none", 0.0)]
    + [("p_floor", value) for value in P_FLOORS]
    + [("rank", value) for value in RANK_CUTS]
    + [("relative", value) for value in RELATIVE_CUTS]
)
EV_THRESHOLDS = calibration.EV_THRESHOLDS
EV_BANDS = calibration.EV_BANDS


def label(kind: str, value: float) -> str:
    return {"none": "なし", "p_floor": f"勝率{value:.1%}未満を0%", "rank": f"{int(value)}位より下を0%",
            "relative": f"1位の{value:.0%}未満を0%"}[kind]


def zero_low(frame: pd.DataFrame, kind: str, value: float) -> pd.Series:
    p = frame["ranker_win_probability"]
    if kind == "none":
        keep = pd.Series(True, index=frame.index)
    elif kind == "p_floor":
        keep = p >= value
    elif kind == "rank":
        keep = frame["prediction_rank"] <= value
    else:
        keep = p >= value * p.groupby(frame["race_id"]).transform("max")
    return calibration.normalise(p.where(keep, 0.0), frame["race_id"])


def odds_band_ece(frame: pd.DataFrame, probability: pd.Series) -> float:
    grouped = pd.DataFrame({"p": probability, "y": frame["target"], "band": calibration.odds_band(frame["win_odds"])}).groupby(
        "band", observed=True).agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean"))
    return float((grouped["n"] * (grouped["p"] - grouped["y"]).abs()).sum() / grouped["n"].sum())


def evaluate(frame: pd.DataFrame, column: str) -> dict:
    p, y = frame[column], frame["target"]
    winners = frame[y == 1]
    return {"ece_odds_band_pct": odds_band_ece(frame, p) * 100, "brier_x1000": float(((p - y) ** 2).mean() * 1000),
            "winner_logloss_clip1e-3": float(-np.log(winners[column].clip(1e-3)).mean()),
            "winner_zero_pct": float((winners[column] == 0).mean() * 100),
            "zero_horse_share_pct": float((p == 0).mean() * 100)}


def select(train: pd.DataFrame) -> tuple[str, float, float]:
    best = None
    for kind, value in CANDIDATES:
        ece = odds_band_ece(train, zero_low(train, kind, value))
        if best is None or ece < best[2]:
            best = (kind, value, ece)
    return best


def no_renormalise_grid(test: pd.DataFrame) -> pd.DataFrame:
    """0%にするだけで再正規化しない場合。残した馬の勝率はモデルのまま(合計が1未満になる)。"""
    rows = []
    for kind, value in CANDIDATES:
        keep = zero_low(test, kind, value) > 0
        raw = test["ranker_win_probability"].where(keep, 0.0)
        kept = test[keep].assign(p=raw[keep])
        by_p = kept.assign(band=pd.cut(kept["p"], [0, .02, .05, .1, .15, .2, .3, .4, .6, 1.01], right=False)).groupby(
            "band", observed=True).agg(n=("target", "size"), p=("p", "mean"), y=("target", "mean"))
        by_odds = kept.assign(band=calibration.odds_band(kept["win_odds"])).groupby("band", observed=True).agg(
            n=("target", "size"), p=("p", "mean"), y=("target", "mean"))
        scored = kept.assign(ev=kept["p"] * kept["win_odds"], p_pick=kept["p"])
        picks = scored.loc[scored.groupby("race_id")["ev"].idxmax()]
        winners = test[test["target"] == 1]
        rows.append({"rule": label(kind, value), "kept_horse_pct": float(keep.mean() * 100),
                     "winner_zero_pct": float((~keep)[winners.index].mean() * 100),
                     "kept_ece_odds_band_pct": float((by_odds["n"] * (by_odds["p"] - by_odds["y"]).abs()).sum() / by_odds["n"].sum() * 100),
                     "kept_ece_p_band_pct": float((by_p["n"] * (by_p["p"] - by_p["y"]).abs()).sum() / by_p["n"].sum() * 100),
                     "kept_pred_over_actual": float(kept["p"].sum() / kept["target"].sum()),
                     **{f"max_ev_{k}": v for k, v in calibration.summarise(picks).items() if k in ("hit_rate_pct", "roi_pct", "se_pt")},
                     "picked_100plus_pct": float((picks["win_odds"] >= 100).mean() * 100)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runners, top = selection.load()
    runners = runners.join(top[["クラス", "芝ダ距離", "頭数帯", "競馬場", "year"]], on="race_id")
    test = runners[runners["year"].isin(TEST_YEARS)].copy()

    # 1) 固定閾値ごとの検証期間の成績(参考。選択には使わない)
    rows = []
    for kind, value in CANDIDATES:
        column = f"p_{kind}_{value}"
        test[column] = zero_low(test, kind, value)
        picks = calibration.pick_max_ev(test, column)
        rows.append({"rule": label(kind, value), **evaluate(test, column), "max_ev_roi_pct": calibration.summarise(picks)["roi_pct"],
                     "max_ev_hit_pct": calibration.summarise(picks)["hit_rate_pct"],
                     "picked_100plus_pct": (picks["win_odds"] >= 100).mean() * 100})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "fixed_threshold_grid_test_years.csv", index=False)
    no_renormalise_grid(test.drop(columns=[c for c in test.columns if c.startswith("p_")])).to_csv(
        OUT / "no_renormalise_grid_test_years.csv", index=False)

    # 2) walk-forward: 過去データでECE最小の閾値を選び、翌年に当てる
    chosen, parts = [], []
    for year in TEST_YEARS:
        kind, value, ece = select(runners[runners["year"] < year])
        part = runners[runners["year"] == year].copy()
        part["p_wf"] = zero_low(part, kind, value)
        part["p_none"] = zero_low(part, "none", 0.0)
        parts.append(part)
        chosen.append({"test_year": year, "rule": label(kind, value), "kind": kind, "value": value, "train_ece_pct": ece * 100})
    frame = pd.concat(parts)
    pd.DataFrame(chosen).to_csv(OUT / "walk_forward_choice.csv", index=False)

    summary = {}
    for key in ("p_none", "p_wf"):
        picks = calibration.pick_max_ev(frame, key)
        summary[key] = {**evaluate(frame, key), **calibration.summarise(picks),
                        "picked_100plus_pct": float((picks["win_odds"] >= 100).mean() * 100)}
        calibration.calibration_by_odds(frame, key).to_csv(OUT / f"calibration_by_odds_{key}.csv", index=False)
        pband = pd.cut(frame[key], [0, 1e-9, .02, .05, .1, .15, .2, .3, .4, .6, 1.01], right=False)
        by_p = frame.groupby(pband, observed=True).agg(horses=("target", "size"), wins=("target", "sum"),
                                                        predicted_pct=(key, "mean"), actual_pct=("target", "mean"))
        by_p[["predicted_pct", "actual_pct"]] *= 100
        by_p.reset_index(names="p_band").to_csv(OUT / f"calibration_by_p_{key}.csv", index=False)
        if key == "p_wf":
            banded = picks.assign(ev_band=pd.cut(picks["ev"], EV_BANDS, right=False))
            pd.DataFrame([{"ev_band": str(b), **calibration.summarise(g)} for b, g in banded.groupby("ev_band", observed=True)]).to_csv(
                OUT / "max_ev_by_ev_band.csv", index=False)
            pd.DataFrame([{"rule": f"最大EV & EV>={t}", **calibration.summarise(picks[picks["ev"] >= t])} for t in EV_THRESHOLDS]).to_csv(
                OUT / "max_ev_by_threshold.csv", index=False)
            for dimension in ["クラス", "芝ダ距離", "頭数帯", "競馬場", "year"]:
                pd.DataFrame([{"condition": v, **calibration.summarise(g)} for v, g in picks.groupby(dimension)]).to_csv(
                    OUT / f"max_ev_by_{dimension}.csv", index=False)
    (OUT / "summary.json").write_text(
        json.dumps({"choice": chosen, "summary": summary}, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    pd.set_option("display.width", 240)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    print(grid.to_string(index=False))
    print(pd.DataFrame(chosen).to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
