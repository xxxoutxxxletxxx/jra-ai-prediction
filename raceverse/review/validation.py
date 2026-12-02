"""検証ユーティリティ(仕様8 Phase 4 / リーク検査)。

  profile_next_run_validation : 能力プロファイルが「次走の補正時計」をどれだけ説明するか(k・半減期のグリッド, 時系列で分割)
  winner_logloss              : 事前プロファイルの softmax による勝ち馬 Logloss(温度は学習期間のみで決める)
  future_invariance_check     : 未来のレースを書き換えても過去の出力が変わらないことの検査
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from raceverse.review.profile_model import ProfileParams, pre_race_profiles


def profile_next_run_validation(frame: pd.DataFrame, grid: Iterable[ProfileParams], test_start: str,
                                test_end: Optional[str] = None) -> pd.DataFrame:
    """frame: pre_race_profiles の入力列。[test_start, test_end] の走を検証。誤差は clip 済み目的変数との RMSE。"""
    test_start = pd.Timestamp(test_start)
    test_end = pd.Timestamp(test_end) if test_end else pd.Timestamp.max
    rows: List[Dict] = []
    keyed = frame.set_index(["race_id", "horse_id"])
    for params in grid:
        profile = pre_race_profiles(frame, params).set_index(["race_id", "horse_id"])
        joined = profile.join(keyed[["date", "absolute_speed_figure"]], how="inner")
        target = joined["absolute_speed_figure"].clip(*params.perf_clip)
        mask = (joined["date"] >= test_start) & (joined["date"] <= test_end) & target.notna() & joined["base_ability_seconds"].notna() & (joined["prior_races"] >= 1)
        error = joined.loc[mask, "base_ability_seconds"] - target[mask]
        naive = joined.loc[mask, "observed_skill_seconds"] - target[mask]
        rows.append({"k": params.k, "half_life_days": params.half_life_days, "n": int(mask.sum()),
                     "rmse_shrunk": float(np.sqrt(np.mean(error ** 2))), "rmse_observed_only": float(np.sqrt(np.nanmean(naive ** 2))),
                     "corr_shrunk": float(np.corrcoef(joined.loc[mask, "base_ability_seconds"], target[mask])[0, 1])})
    return pd.DataFrame(rows)


def winner_logloss(frame: pd.DataFrame, ability_col: str, finish_col: str, train_end: str, test_start: str, test_end: str,
                   temperatures: Sequence[float] = (0.3, 0.5, 0.7, 1.0, 1.4, 2.0)) -> Dict[str, float]:
    """レース内 softmax(ability/T) の勝ち馬 Logloss と Top1。T は train_end 以前の走だけで選ぶ。"""
    work = frame[frame[ability_col].notna()].copy()
    work["is_winner"] = (work[finish_col] == 1).astype(float)

    def evaluate(subset: pd.DataFrame, temperature: float):
        losses, hits = [], []
        for _, group in subset.groupby("race_id", sort=False):
            if group["is_winner"].sum() != 1 or len(group) < 3:
                continue
            logits = group[ability_col].to_numpy() / temperature
            logits = logits - logits.max()
            prob = np.exp(logits) / np.exp(logits).sum()
            winner = int(np.argmax(group["is_winner"].to_numpy()))
            losses.append(-np.log(max(prob[winner], 1e-12)))
            hits.append(int(np.argmax(prob) == winner))
        return (float(np.mean(losses)) if losses else np.nan), (float(np.mean(hits)) if hits else np.nan), len(losses)

    train = work[work["date"] <= pd.Timestamp(train_end)]
    best = min(temperatures, key=lambda t: evaluate(train, t)[0])
    test = work[(work["date"] >= pd.Timestamp(test_start)) & (work["date"] <= pd.Timestamp(test_end))]
    loss, top1, n = evaluate(test, best)
    return {"temperature": best, "winner_logloss": loss, "top1": top1, "n_races": n}


def future_invariance_check(compute: Callable[[pd.DataFrame], pd.DataFrame], races: pd.DataFrame, cutoff: pd.Timestamp,
                            perturb: Callable[[pd.DataFrame], pd.DataFrame], key: str = "race_id",
                            columns: Optional[Sequence[str]] = None, tol: float = 1e-9) -> Dict[str, object]:
    """cutoff 以降のレースだけを perturb で書き換えて再計算し、cutoff より前のレースの出力が変わらないかを返す。

    compute(races) は race_id を含む DataFrame を返す関数。cutoff より前の行は月単位の境界で完全一致すること。
    """
    month_cut = pd.Timestamp(cutoff).to_period("M").start_time
    base = compute(races)
    changed = perturb(races[races["date"] >= month_cut].copy())
    modified = pd.concat([races[races["date"] < month_cut], changed], ignore_index=True)
    again = compute(modified)
    past_ids = set(races.loc[races["date"] < month_cut, key])
    a = base[base[key].isin(past_ids)].sort_values(key).reset_index(drop=True)
    b = again[again[key].isin(past_ids)].sort_values(key).reset_index(drop=True)
    columns = list(columns) if columns else [c for c in a.columns if c != key and pd.api.types.is_numeric_dtype(a[c])]
    diffs = {}
    for column in columns:
        delta = np.nanmax(np.abs(a[column].to_numpy(dtype=float) - b[column].to_numpy(dtype=float))) if len(a) else 0.0
        diffs[column] = float(delta) if np.isfinite(delta) else 0.0
    return {"max_abs_diff": diffs, "passed": all(v <= tol for v in diffs.values()), "n_past_races": len(past_ids)}
