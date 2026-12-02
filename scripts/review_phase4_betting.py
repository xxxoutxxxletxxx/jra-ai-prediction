"""Phase 4 の保存済み walk-forward 予測(`scripts/review_phase4_ablation.py`)から、的中率・回収率を買い方別に集計する。

予測は再計算しない(同じ月次walk-forward・同じレース・同じ確定オッズ)。回収率は確定オッズによる事後値で、発走前に同じオッズで買えたとは限らない。
買い方(100円/レース):
  top1_all        予測1位の単勝を全レースで買う
  rule            本番の買い目ルール(`src/betting_rules.decide_bet`: 3倍未満は予測勝率40%以上、5〜20倍は無条件、他は見送り)
  ev>=X           予測1位のうち 予測勝率×単勝オッズ ≥ X のものだけ(X=1.0/1.1/1.2)
  favorite        1番人気の単勝を全レースで買う(市場のベンチマーク。回顧特徴を使う腕とは無関係)
  python scripts/review_phase4_betting.py [--bootstrap 2000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.betting_rules import decide_bet  # noqa: E402

PREDICTION_DIR = ROOT / "data" / "cache" / "review" / "phase4"
OUT_DIR = ROOT / "reports" / "review" / "phase4"
ARMS = {
    "baseline": "baseline", "baseline+review": "baseline_plus_review", "baseline+review_v2": "baseline_plus_review_v2",
    "baseline+review_v2_nogoing": "baseline_plus_review_v2_nogoing",
}
COLUMNS = ["race_id", "date", "win_odds", "win_payout", "popularity", "target", "prediction_rank", "ranker_win_probability"]
STAKE = 100.0


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PREDICTION_DIR / f"predictions_{ARMS[name]}.parquet", columns=COLUMNS)


def strategies(frame: pd.DataFrame) -> dict:
    """戦略名 → 買ったレースの行(1レース1頭)。"""
    top1 = frame[frame["prediction_rank"] == 1].drop_duplicates("race_id").set_index("race_id")
    odds, probability = top1["win_odds"].to_numpy(), top1["ranker_win_probability"].to_numpy()
    rule = np.array([decide_bet(o, p)[0] for o, p in zip(odds, probability)])
    out = {"top1_all": top1, "rule": top1[rule]}
    for threshold in (1.0, 1.1, 1.2):
        out[f"ev>={threshold}"] = top1[probability * odds >= threshold]
    return out


def favorite(frame: pd.DataFrame) -> pd.DataFrame:
    fav = frame[frame["popularity"] == 1]
    return fav.sort_values("win_odds").drop_duplicates("race_id").set_index("race_id")  # 同率1番人気はオッズ最小の1頭


def summarize(bets: pd.DataFrame) -> dict:
    n = len(bets)
    if n == 0:
        return {"bets": 0, "hit_rate": np.nan, "roi": np.nan, "profit": 0.0, "avg_odds": np.nan}
    return {"bets": n, "hit_rate": float(bets["target"].mean()), "roi": float(bets["win_payout"].sum() / (n * STAKE) * 100),
            "profit": float(bets["win_payout"].sum() - n * STAKE), "avg_odds": float(bets["win_odds"].mean())}


def bootstrap_roi(bets: pd.DataFrame, n: int, seed: int = 0) -> tuple:
    """レース単位のブートストラップによるROIの95%区間。"""
    if len(bets) < 30:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    payout = bets["win_payout"].to_numpy()
    samples = rng.choice(payout, size=(n, len(payout)), replace=True).mean(axis=1) / STAKE * 100
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def paired_roi_diff(base_bets: pd.DataFrame, arm_bets: pd.DataFrame, races: pd.Index, n: int, seed: int = 0) -> dict:
    """同じレースの集合上での ROI(全レース分母=買わなければ0円) の差のブートストラップ。買い方が違うので「全レース平均の払戻」で比べる。"""
    a = base_bets["win_payout"].reindex(races).fillna(0.0).to_numpy()
    b = arm_bets["win_payout"].reindex(races).fillna(0.0).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(races), size=(n, len(races)))
    diff = (b[idx].mean(axis=1) - a[idx].mean(axis=1))
    return {"mean_diff_yen_per_race": float((b - a).mean()), "ci_low": float(np.percentile(diff, 2.5)), "ci_high": float(np.percentile(diff, 97.5))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    frames = {name: load(name) for name in ARMS}
    races = frames["baseline"].drop_duplicates("race_id").set_index("race_id").index
    dates = frames["baseline"].drop_duplicates("race_id").set_index("race_id")["date"]
    rows, yearly, bands, diffs = [], [], [], {}
    fav = favorite(frames["baseline"])
    row = {"arm": "favorite(1番人気)", "strategy": "favorite", **summarize(fav)}
    row["roi_ci_low"], row["roi_ci_high"] = bootstrap_roi(fav, args.bootstrap)
    rows.append(row)
    base_strategies = strategies(frames["baseline"])
    for name, frame in frames.items():
        for strategy, bets in strategies(frame).items():
            row = {"arm": name, "strategy": strategy, **summarize(bets)}
            row["roi_ci_low"], row["roi_ci_high"] = bootstrap_roi(bets, args.bootstrap)
            rows.append(row)
            if name != "baseline":
                diffs[f"{name} | {strategy}"] = paired_roi_diff(base_strategies[strategy], bets, races, args.bootstrap)
        top1 = strategies(frame)["top1_all"]
        year = (dates.reindex(top1.index).dt.year - (dates.reindex(top1.index).dt.month < 9).astype(int)).rename("season")  # 9月始まりの5年窓
        for season, group in top1.groupby(year):
            yearly.append({"arm": name, "season(9月始まり)": f"{int(season)}-09〜", **summarize(group)})
        odds_band = pd.cut(top1["win_odds"], [0, 3, 5, 10, 20, 1e9], right=False, labels=["<3", "3-5", "5-10", "10-20", "20+"])
        for band, group in top1.groupby(odds_band, observed=True):
            bands.append({"arm": name, "odds_band": str(band), **summarize(group)})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "betting_summary.csv", index=False)
    pd.DataFrame(yearly).to_csv(OUT_DIR / "betting_by_season.csv", index=False)
    pd.DataFrame(bands).to_csv(OUT_DIR / "betting_by_odds_band.csv", index=False)
    (OUT_DIR / "betting_paired_vs_baseline.json").write_text(json.dumps(diffs, indent=2, ensure_ascii=False), encoding="utf-8")
    def md(frame: pd.DataFrame) -> str:
        frame = frame.reset_index(drop=True)
        cells = [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in r] for r in frame.itertuples(index=False, name=None)]
        return "\n".join(["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)] + ["| " + " | ".join(r) + " |" for r in cells])

    summary, seasons, band_frame = pd.DataFrame(rows), pd.DataFrame(yearly), pd.DataFrame(bands)
    paired = pd.DataFrame([{"arm | strategy": k, **v} for k, v in diffs.items()])
    focus = ["baseline", "baseline+review_v2_nogoing"]
    report = ["# Phase 4 買い方別バックテスト(的中率・回収率)", "",
              "`python scripts/review_phase4_betting.py`。保存済みの月次walk-forward予測(2021-09〜2026-08, 6,317レース)を、買い方別に集計した。"
              "100円/レース。**回収率は確定オッズによる事後値**で、発走前に同じオッズで買えたとは限らない。roi_ci は買ったレース単位のブートストラップ95%区間。", "",
              "## 1. 買い方別", "", md(summary), "",
              "## 2. 差(全レース平均の払戻円/レース, arm − baseline。買わなかったレースは0円)", "", md(paired), "",
              "## 3. 季節別(予測1位の全賭け)", "", md(seasons[seasons["arm"].isin(focus)]), "",
              "## 4. 単勝オッズ帯別(予測1位の全賭け)", "", md(band_frame[band_frame["arm"].isin(focus)]), ""]
    (OUT_DIR / "betting_report.md").write_text("\n".join(report), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
