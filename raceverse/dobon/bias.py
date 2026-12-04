"""内外の馬場バイアスと、今走の枠との関係(内有利なのに外枠など)。

レースごとの内外差 bias = 外枠(馬番位置が後ろ1/3)の平均相対着順 - 内枠(前1/3)の平均相対着順(正=内が有利)。
- `bias`  (前日まで): 同じ競馬場・同じ芝ダの、過去21日以内の直近2開催日の bias の平均(K=3で0へ縮小)。
- `biasd` (当日)    : 同じ日・競馬場・芝ダの、今走より前の番号のレースの bias(当日の発走済みレースの結果が必要)。
今走の枠が馬場の傾きに逆らう度合い penalty = ib * (2*馬番位置-1)。正=不利(内有利で外枠、または外有利で内枠)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

K_BIAS = 3.0
LOOKBACK_DAYS = 21
MIN_GROUP = 3
BIAS_FLAG = 0.05
OUTER_FROM = 2 / 3
DAY_KEYS = ["venue", "surface", "date"]


def race_bias(runs: pd.DataFrame) -> pd.DataFrame:
    """確定済みレースごとの bias。runs は `history.add_relative_finish` 済み(rel, gate_pos)。"""
    done = runs[(~runs["is_upcoming"]) & runs["rel"].notna()]
    inner, outer = done["gate_pos"] <= 1 / 3, done["gate_pos"] >= OUTER_FROM
    frame = done[["race_id"] + DAY_KEYS + ["race_num"]].assign(
        in_n=inner.astype(float), in_s=done["rel"].where(inner, 0.0), out_n=outer.astype(float), out_s=done["rel"].where(outer, 0.0))
    race = frame.groupby(["race_id"] + DAY_KEYS + ["race_num"], sort=False)[["in_n", "in_s", "out_n", "out_s"]].sum().reset_index()
    valid = (race["in_n"] >= MIN_GROUP) & (race["out_n"] >= MIN_GROUP)
    race["bias"] = np.where(valid, race["out_s"] / race["out_n"].clip(lower=1) - race["in_s"] / race["in_n"].clip(lower=1), np.nan)
    return race[["race_id"] + DAY_KEYS + ["race_num", "bias"]]


def _previous_days(runs: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """各(競馬場, 芝ダ, 日付)について、その日より前の直近2開催日(21日以内)の bias 合計と件数。"""
    valid = races[races["bias"].notna()]
    daily = valid.groupby(DAY_KEYS, sort=True).agg(b_sum=("bias", "sum"), b_n=("bias", "size")).reset_index()
    daily = daily.sort_values(["venue", "surface", "date"], kind="stable")
    g = daily.groupby(["venue", "surface"], sort=False)
    daily["p_date"], daily["p_sum"], daily["p_n"] = g["date"].shift(1), g["b_sum"].shift(1), g["b_n"].shift(1)
    daily["l_date"] = daily["date"]
    queries = runs[DAY_KEYS].drop_duplicates().sort_values("date", kind="stable")
    last = pd.merge_asof(queries, daily.sort_values("date", kind="stable"), on="date", by=["venue", "surface"], allow_exact_matches=False,
                         suffixes=("", "_daily"))
    use_last = ((last["date"] - last["l_date"]).dt.days <= LOOKBACK_DAYS).to_numpy()
    use_prev = use_last & ((last["date"] - last["p_date"]).dt.days <= LOOKBACK_DAYS).to_numpy()
    last["w_sum"] = np.where(use_last, last["b_sum"], 0.0) + np.where(use_prev, last["p_sum"].fillna(0.0), 0.0)
    last["w_n"] = np.where(use_last, last["b_n"], 0.0) + np.where(use_prev, last["p_n"].fillna(0.0), 0.0)
    return last[DAY_KEYS + ["w_sum", "w_n"]]


def _same_day(runs: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """各レースについて、同じ日・競馬場・芝ダの、より前の番号のレースの bias 合計と件数。"""
    keys = DAY_KEYS + ["race_num"]
    targets = runs[keys].drop_duplicates()
    earlier = races[races["bias"].notna()][DAY_KEYS + ["race_num", "bias"]].rename(columns={"race_num": "earlier_num"})
    pairs = targets.merge(earlier, on=DAY_KEYS, how="inner")
    pairs = pairs[pairs["earlier_num"] < pairs["race_num"]]
    total = pairs.groupby(keys, sort=False)["bias"].agg(d_sum="sum", d_n="size").reset_index()
    return targets.merge(total, on=keys, how="left")


def bias_features(runs: pd.DataFrame) -> pd.DataFrame:
    """runs の行ごとの bias / biasd 特徴。runs は `history.add_relative_finish` 済み。"""
    races = race_bias(runs)
    window = runs[DAY_KEYS].merge(_previous_days(runs, races), on=DAY_KEYS, how="left").set_index(runs.index)
    same_day = runs[DAY_KEYS + ["race_num"]].merge(_same_day(runs, races), on=DAY_KEYS + ["race_num"], how="left").set_index(runs.index)
    gate = runs["gate_pos"].to_numpy(dtype=float)
    out = pd.DataFrame(index=runs.index)
    for name, sums, counts in (("prev", window["w_sum"], window["w_n"]), ("day", same_day["d_sum"], same_day["d_n"])):
        n = counts.fillna(0.0).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            ib = np.where(n > 0, sums.fillna(0.0).to_numpy() / (n + K_BIAS), np.nan)
        out[f"ib_{name}"], out[f"ib_{name}_n"] = ib, n
        out[f"ib_gate_penalty_{name}"] = ib * (2 * gate - 1)
        out[f"ib_flag_{name}"] = np.where(np.isfinite(ib), ((ib >= BIAS_FLAG) & (gate >= OUTER_FROM)).astype(float), np.nan)
    out["gate_pos"] = gate
    return out
