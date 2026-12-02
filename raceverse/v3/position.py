"""Formation: 枠順・コース条件・隣接馬から、序盤にどの位置を取れるかの確率分布を推定する。

観測できる位置は「最初に観測できるコーナー通過順の相対位置」(0=先頭〜1=最後方。回顧の `first_corner_relative_position`)
で、スタート直後の位置・出遅れ・不利は直接観測できない(不利DBなし)。ここでの「位置」はその代理であり、
位置取りに使う脚の量(`fm_pos_load`)は観測不能な消費の**代理指標**で確定値ではない。

馬の好み(希望位置) pref = 過去走の位置の減衰加重平均(半減期180日)を0.5へ縮小。使うのは対象日より前の走だけ。
位置の分布は LightGBM(平均+分位 10/25/50/75/90%)で、四半期ごとに「その時点より前の走」だけで再学習する(walk-forward)。
  hist モデル: 馬の履歴のみ(pref, ばらつき, 能力, 頭数, 距離, 芝ダ)
  gate モデル: hist + 枠・隣接馬の先行力・先行馬数・最初のコーナーまでの距離・ダートの芝スタート
  gate_only  : 馬の履歴を使わず枠・コース条件だけ(= 平均的な馬がその枠から取る位置 nat)
本来より後方になる確率 fm_back_prob = P(位置 > pref + δ)。内枠(枠位置<1/3)なら包まれ確率、外枠(>=2/3)なら取れない確率として分解する。
差し・追込馬(pref が後方)は「後方になった」こと自体を不利とみなさない(pref との差だけを見る)。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from raceverse.v3.data import day_numbers, decay_matrix

HALF_LIFE_DAYS = 180.0
K_PREF = 1.5
BACK_DELTA = 0.15
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
FRONT_CUT = 0.30

# ダートの芝スタート: NL_CS_COURSE.CourseEx に明記があるコースだけ。記述が無いコースはダートスタートで確定(0)。
# (競馬場, 距離, TrackCD) -> (芝スタート, 枠で芝距離が変わる, 内枠の芝距離m, 外枠の芝距離m)。距離の記述が無ければ NaN。
TURF_START: Dict[Tuple[str, int, str], Tuple[int, int, float, float]] = {
    ("03", 1150, "24"): (1, 1, np.nan, np.nan),   # 福島ダ1150: スタート地点は芝、斜めに芝とダートの境目を横切る
    ("04", 1200, "23"): (1, 1, np.nan, np.nan),   # 新潟ダ1200: 内と外では芝を走る距離が異なる
    ("05", 1600, "23"): (1, 1, 150.0, 180.0),     # 東京ダ1600: 内枠でも約150m、外はそれより約30m長い
    ("06", 1200, "24"): (1, 1, np.nan, np.nan),   # 中山ダ1200: 芝コーススタート
    ("07", 1400, "23"): (1, 0, 200.0, 200.0),     # 中京ダ1400: 約200m芝
    ("08", 1400, "24"): (1, 0, 200.0, 200.0),     # 京都ダ1400: 約200m芝
    ("09", 1400, "24"): (1, 0, np.nan, np.nan),   # 阪神ダ1400: 芝ポケット
    ("09", 2000, "24"): (1, 0, np.nan, np.nan),   # 阪神ダ2000: 芝内回り4角ポケット
}

HIST_FEATURES = ["pref", "pref_sd", "pref_n", "early_position_ability", "field_size", "distance_m", "surf_idx"]
GATE_FEATURES = HIST_FEATURES + [
    "gp", "umaban", "nbr_in_min", "nbr_out_min", "nbr_in1", "nbr_out1", "front_cnt", "front_cnt_in", "front_cnt_out",
    "pref_rank", "first_turn_m", "turf_start", "turf_gate_dep", "turf_start_m", "turf_gate_x", "track_code"]
GATE_ONLY_FEATURES = ["field_size", "distance_m", "surf_idx", "gp", "umaban", "first_turn_m", "turf_start", "turf_gate_dep",
                      "turf_start_m", "turf_gate_x", "track_code"]


def add_turf_start(runs: pd.DataFrame) -> pd.DataFrame:
    """ダートの芝スタート情報。枠で芝距離が変わるコースは内→外へ補間(距離が分かる場合のみ)。"""
    keys = list(zip(runs["track"].astype(str), runs["distance_m"].fillna(0).astype(int), runs["track_cd"].astype(str)))
    info = [TURF_START.get(k, (0, 0, np.nan, np.nan)) for k in keys]
    out = runs.copy()
    out["turf_start"] = [i[0] for i in info]
    out["turf_gate_dep"] = [i[1] for i in info]
    inner = np.array([i[2] for i in info], dtype=float)
    outer = np.array([i[3] for i in info], dtype=float)
    gp = out["gp"].to_numpy(dtype=float)
    out["turf_start_m"] = inner + (outer - inner) * gp
    out["turf_gate_x"] = out["turf_gate_dep"] * gp
    out.loc[out["surf_idx"] != 1, ["turf_start", "turf_gate_dep", "turf_gate_x"]] = 0
    return out


def horse_position_history(runs: pd.DataFrame, k: float = K_PREF, half_life: float = HALF_LIFE_DAYS) -> pd.DataFrame:
    """馬ごと・走ごとの pref / pref_sd / pref_n(その走の直前まで)。履歴なしは pref=0.5, pref_n=0。"""
    runs = runs.reset_index(drop=True)
    n = len(runs)
    pref, sd, weight = np.full(n, 0.5), np.full(n, np.nan), np.zeros(n)
    days = day_numbers(runs["date"])
    pos = runs["first_corner_relative_position"].to_numpy(dtype=float)
    for _, index in runs.groupby("horse_id", sort=False).indices.items():
        w = decay_matrix(days[index], half_life)
        p = pos[index]
        ok = np.isfinite(p)
        w = w * ok[None, :]
        s = w.sum(axis=1)
        pv = np.where(ok, p, 0.0)
        num = w @ pv
        pref[index] = (num + 0.5 * k) / (s + k)
        mean_obs = np.divide(num, s, out=np.zeros_like(s), where=s > 0)
        var = np.divide((w * (pv[None, :] - mean_obs[:, None]) ** 2).sum(axis=1), s, out=np.full_like(s, np.nan), where=s > 0)
        sd[index] = np.where(s >= 1.5, np.sqrt(var), np.nan)
        weight[index] = s
    out = runs[["race_id", "horse_id"]].copy()
    out["pref"], out["pref_sd"], out["pref_n"] = pref, sd, weight
    return out


def add_race_context(frame: pd.DataFrame) -> pd.DataFrame:
    """枠位置・隣接馬(馬番±1,±2)の先行力・先行候補数・レース内の先行順位。pref は過去走だけから作った値。"""
    f = frame.sort_values(["race_id", "umaban"], kind="stable").copy()
    n = f["field_size"].where(f["field_size"] > 1, np.nan)
    f["gp"] = ((f["umaban"] - 1) / (n - 1)).clip(0, 1)
    g = f.groupby("race_id", sort=False)["pref"]
    f["nbr_in1"], f["nbr_in2"] = g.shift(1), g.shift(2)
    f["nbr_out1"], f["nbr_out2"] = g.shift(-1), g.shift(-2)
    # 端(隣が居ない)は1.0(後方=競合なし)として扱う
    f["nbr_in_min"] = f[["nbr_in1", "nbr_in2"]].min(axis=1).fillna(1.0)
    f["nbr_out_min"] = f[["nbr_out1", "nbr_out2"]].min(axis=1).fillna(1.0)
    f["nbr_in1"], f["nbr_out1"] = f["nbr_in1"].fillna(1.0), f["nbr_out1"].fillna(1.0)
    front = (f["pref"] < FRONT_CUT).astype(float)
    cum = front.groupby(f["race_id"], sort=False).cumsum()
    total = front.groupby(f["race_id"], sort=False).transform("sum")
    f["front_cnt"] = total
    f["front_cnt_in"] = cum - front
    f["front_cnt_out"] = total - cum
    f["pref_rank"] = f.groupby("race_id", sort=False)["pref"].rank(method="average", pct=True)
    return f.reindex(frame.index)


def _fit(kind: str, x: pd.DataFrame, y: np.ndarray, alpha: float = 0.5) -> LGBMRegressor:
    common = dict(n_estimators=160, learning_rate=0.07, num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.9, random_state=42, verbosity=-1, n_jobs=-1)
    model = LGBMRegressor(objective="regression", **common) if kind == "mean" else LGBMRegressor(objective="quantile", alpha=alpha, **common)
    return model.fit(x, y)


def prob_exceed(quantile_values: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """分位点(昇順に補正)から P(X > threshold) を線形補間で求める。範囲外は端の分位点の確率(0.1/0.9)で打ち切り。"""
    q = np.sort(quantile_values, axis=1)
    levels = np.array(QUANTILES)
    out = np.empty(len(threshold))
    for i in range(len(threshold)):
        out[i] = 1.0 - np.interp(threshold[i], q[i], levels)
    return np.clip(out, 0.0, 1.0)


def fit_predict_position(frame: pd.DataFrame, first_train_month: str = "2017-01-01", refit_months: int = 3,
                         min_train_rows: int = 20_000, predict_from: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """frame: build_runs + horse_position_history + add_race_context + add_turf_start 済み。
    refit_months ごとに、その月初より前の走だけで再学習して、その期間の走(未来のレース・出馬表を含む)を予測する。
    predict_from を渡すと、その日を含む期間以降だけを再学習・予測する(本番: 過去分は構築済みの値を使う)。"""
    frame = frame.copy()
    frame["track_code"] = pd.to_numeric(frame["track"], errors="coerce")
    month = pd.to_datetime(frame["date"]).dt.to_period("M").dt.start_time
    pos = frame["first_corner_relative_position"].to_numpy(dtype=float)
    cols = ["fm_pos_exp", "fm_pos_exp_hist", "fm_pos_nat"] + [f"fm_pos_q{int(q * 100)}" for q in QUANTILES]
    out = pd.DataFrame(np.nan, index=frame.index, columns=cols)
    starts = pd.date_range(first_train_month, month.max(), freq=f"{refit_months}MS")
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else month.max() + pd.offsets.MonthBegin(1)
        if predict_from is not None and end <= pd.Timestamp(predict_from):
            continue
        train = ((month < start) & np.isfinite(pos) & (frame["field_size"] >= 5)).to_numpy()
        target = ((month >= start) & (month < end)).to_numpy()
        if train.sum() < min_train_rows or not target.any():
            continue
        y = pos[train]
        xt = frame.loc[target]
        out.loc[target, "fm_pos_exp"] = _fit("mean", frame.loc[train, GATE_FEATURES], y).predict(xt[GATE_FEATURES])
        out.loc[target, "fm_pos_exp_hist"] = _fit("mean", frame.loc[train, HIST_FEATURES], y).predict(xt[HIST_FEATURES])
        out.loc[target, "fm_pos_nat"] = _fit("mean", frame.loc[train, GATE_ONLY_FEATURES], y).predict(xt[GATE_ONLY_FEATURES])
        for q in QUANTILES:
            out.loc[target, f"fm_pos_q{int(q * 100)}"] = _fit("quantile", frame.loc[train, GATE_FEATURES], y, q).predict(xt[GATE_FEATURES])
    return out


def formation_features(frame: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """位置分布から Formation 特徴を作る。frame は pref, gp, first_turn_m, front_cnt を持つ。"""
    out = frame[["race_id", "horse_id"]].copy()
    q = pred[[f"fm_pos_q{int(v * 100)}" for v in QUANTILES]].to_numpy(dtype=float)
    ok = np.isfinite(q).all(axis=1)
    pref = frame["pref"].to_numpy(dtype=float)
    back = np.full(len(frame), np.nan)
    if ok.any():
        back[ok] = prob_exceed(q[ok], pref[ok] + BACK_DELTA)
    out["fm_pos_exp"] = pred["fm_pos_exp"].to_numpy()
    out["fm_pos_sd"] = (pred["fm_pos_q90"] - pred["fm_pos_q10"]).to_numpy() / 2.563
    out["fm_pref"] = pref
    out["fm_pos_shift"] = out["fm_pos_exp"] - pref
    out["fm_back_prob"] = back
    gp = frame["gp"].to_numpy(dtype=float)
    out["fm_inside_squeeze_prob"] = np.where(ok & (gp <= 1 / 3), back, np.where(ok, 0.0, np.nan))
    out["fm_outside_stuck_prob"] = np.where(ok & (gp >= 2 / 3), back, np.where(ok, 0.0, np.nan))
    push = np.maximum(0.0, pred["fm_pos_nat"].to_numpy() - pref)  # 枠が自然に置く位置より前を望む量(=取りに行く量)
    share = (frame["front_cnt"] / frame["field_size"]).to_numpy(dtype=float)
    out["fm_push"] = push
    out["fm_pos_load"] = push * (1.0 + share)
    out["fm_first_turn_m"] = frame["first_turn_m"].to_numpy()
    out["fm_front_share"] = share
    out["fm_turf_start"] = frame["turf_start"].to_numpy()
    out["fm_turf_start_m"] = frame["turf_start_m"].to_numpy()
    out["fm_turf_gate_x"] = frame["turf_gate_x"].to_numpy()
    out["fm_gp"] = gp
    return out
