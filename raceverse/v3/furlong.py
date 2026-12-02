"""ハロン戦(持続距離)の分類・馬ごとの持続適性・事前のハロン戦確率分布。

定義(モデル上の操作的定義。一般的な競馬用語とは一致しない):
- 「Nハロン戦」= 明確に加速した地点からゴールまでが N×200m。ラップは先頭馬の200m区間(最初は端数)。
- 加速の検出: 200m換算ラップ(秒)の列で、巡航区間(2区間目〜onset直前)と終盤区間(onset〜ゴール)の平均差 Δ(秒, 正=終盤が速い)を取る。
  T = Δ / (σ sqrt(1/L + 1/Lc))(L:終盤の区間数, Lc:巡航の区間数, σ=0.35秒)。Δ≥θ かつ T≥τ かつ最後の2区間が巡航より速い(再減速で終わらない)
  onset のうち T が最大のものを採用。1区間だけの偶然の変化は、Δ と区間数を含む T の両方を要求して除く。
  (参考: コース・距離別の基準ラップ z の列で検出すると、基準に含まれる通常の終盤加速を差し引くため「明確な加速」が検出されにくく、
  2019-2021 の適性改善率も低かった(0.0012 vs 0.0018)。そのため実ラップ(秒)で検出し、距離ごとの通常の変動は距離帯別の事前分布で扱う)
- 検出できないレース = 減速戦("decel")。ラップ欠損・基準ラップ標本不足(lap_quality != ok)は判定不能(NaN)で、減速戦にしない。
- クラス: f2(2ハロン), f3, f4, f5p(5ハロン以上), decel。
(θ, τ) は 2019-2021 の適性説明力(期待超過の二乗誤差の改善率)で選び、2022年以降で確認した(θは0.2〜0.5秒でほぼ同じ、τ=3が2より良い)。
短距離(1300m以下)は区間数が少なく検出できず、ほぼ全てが減速戦になる(この距離帯では減速戦は情報の少ないクラス)。

馬ごとの持続適性 apt_f*: 過去走の期待超過 y(基礎能力に対する超過)を、その走のハロン戦クラス別に集計し、母集団のクラス平均(対象月より前)を
引いた残差を Σw·1[class=k]·r / (Σw·1[class=k] + K) に縮小(半減期365日)。履歴の無いクラスは 0 で n=0 を保持する。
予想時点では今走のクラスは分からないため、コース・距離・馬場シナリオ・頭数・先行馬の構成からクラス確率 P(k) を多項ロジットで推定し、
Σ_k P(k)·apt_k を評価に使う(今走の実際のクラスは特徴に入れない)。
"""

from __future__ import annotations

import json
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from raceverse.review.lap_reference import section_lengths
from raceverse.review.stats import past_only_moments
from raceverse.v3.data import day_numbers, decay_matrix, distance_band_name

CLASSES = ("f2", "f3", "f4", "f5p", "decel")
K_APT = 30.0
HALF_LIFE_DAYS = 365.0
MAX_FINAL = 12


SIGMA_LAP_S = 0.35   # 200m換算ラップの巡航中の揺らぎ(秒)の目安。T値の尺度にだけ使う
THETA_S = 0.35       # 巡航より終盤が平均で何秒/200m 速ければ「明確な加速」か
TAU = 3.0            # T値の下限(2019-2021で選択、2022年以降で確認: docs/ 参照)


def detect_acceleration(t200: np.ndarray, theta: float = THETA_S, tau: float = TAU, sigma: float = SIGMA_LAP_S) -> Optional[int]:
    """200m換算ラップ(秒, 先頭が最初の区間)からゴールまでの加速区間数 L を返す。加速なし=0、判定不能=None。"""
    t200 = np.asarray(t200, dtype=float)
    m = len(t200)
    if m < 5 or not np.isfinite(t200).all():
        return None
    best_t, best_l = -np.inf, 0
    for i in range(3, m - 1):
        final, cruise = t200[i:], t200[1:i]  # 最初の区間はスタートの加速・端数を含むため巡航に入れない
        length, cruise_len = len(final), len(cruise)
        if length > MAX_FINAL:
            continue
        delta = cruise.mean() - final.mean()  # 正 = 終盤が速い
        t_stat = delta / (sigma * np.sqrt(1.0 / length + 1.0 / cruise_len))
        if delta >= theta and t_stat >= tau and cruise.mean() - t200[-2:].mean() >= 0.5 * theta and t_stat > best_t:
            best_t, best_l = t_stat, length
    return best_l


def class_from_length(length: Optional[int]) -> Optional[str]:
    if length is None:
        return None
    if length == 0:
        return "decel"
    return "f2" if length <= 2 else "f3" if length == 3 else "f4" if length == 4 else "f5p"


def classify_races(race: pd.DataFrame, theta: float = THETA_S, tau: float = TAU, sigma: float = SIGMA_LAP_S) -> pd.DataFrame:
    """race_id -> accel_sections(NaN=判定不能)/ furlong_class。ラップ欠損・基準不足(lap_quality != ok)・区間数不一致は判定不能。"""
    lengths, classes = [], []
    for laps_json, distance, quality in zip(race["laps_json"], race["distance_m"], race["lap_quality"]):
        undetermined = (np.nan, None)
        result = undetermined
        if quality == "ok" and isinstance(laps_json, str) and pd.notna(distance):
            laps = np.array(json.loads(laps_json), dtype=float)
            sections = section_lengths(int(distance))
            if len(laps) == len(sections) and (laps > 0).all():
                found = detect_acceleration(laps * 200.0 / sections, theta, tau, sigma)
                if found is not None:
                    result = (float(found), class_from_length(found))
        lengths.append(result[0])
        classes.append(result[1])
    out = race[["race_id"]].copy()
    out["accel_sections"] = lengths
    out["furlong_class"] = classes
    return out


def _population_class_mean(runs: pd.DataFrame) -> np.ndarray:
    """各走が属するレースのクラス別の期待超過平均(その走の月より前の全走から)。標本不足は0。"""
    work = runs[["furlong_class", "date", "y"]].copy()
    work["furlong_class"] = work["furlong_class"].fillna("none")
    moments = past_only_moments(work, ["furlong_class"], work["date"], "y")
    return np.where(moments["n"].to_numpy() >= 500, moments["mean"].to_numpy(), 0.0)


def furlong_aptitude(runs: pd.DataFrame, k: float = K_APT, half_life: float = HALF_LIFE_DAYS,
                     sigma: float = 1.4) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """runs: build_runs + furlong_class。戻り値: (馬×走の v3_apt_*/_n/_se, 評価用の表(u, pred, furlong_class, date))。"""
    runs = runs.reset_index(drop=True)
    n = len(runs)
    ybar = _population_class_mean(runs)
    resid = runs["y"].to_numpy(dtype=float) - ybar
    cls = runs["furlong_class"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).astype(int).to_numpy()
    apt = np.zeros((n, len(CLASSES)))
    cnt = np.zeros((n, len(CLASSES)))
    days = day_numbers(runs["date"])
    for _, index in runs.groupby("horse_id", sort=False).indices.items():
        w = decay_matrix(days[index], half_life)
        r = resid[index]
        c = cls[index]
        ok = np.isfinite(r) & (c >= 0)
        for j in range(len(CLASSES)):
            m = ok & (c == j)
            den = w @ m
            apt[index, j] = (w @ np.where(m, r, 0.0)) / (den + k)
            cnt[index, j] = den
    out = runs[["race_id", "horse_id"]].copy()
    for j, name in enumerate(CLASSES):
        out[f"v3_apt_{name}"] = apt[:, j]
        out[f"v3_apt_{name}_n"] = cnt[:, j]
        out[f"v3_apt_{name}_se"] = sigma / np.sqrt(cnt[:, j] + k)
    own = np.where(cls >= 0, apt[np.arange(n), np.maximum(cls, 0)], np.nan)
    target = pd.DataFrame({"date": runs["date"], "u": resid, "pred": own, "furlong_class": runs["furlong_class"]})
    return out, target


def aptitude_improvement(target: pd.DataFrame, start: str, end: str) -> float:
    """改善率 = 1 - Σ(u - 予測)² / Σu²。u は母集団クラス平均を引いた期待超過、予測はその走のクラスの事前適性。"""
    t = target[(target["date"] >= start) & (target["date"] < end)].dropna(subset=["u", "pred"])
    if t.empty:
        return float("nan")
    return float(1.0 - np.sum((t["u"] - t["pred"]) ** 2) / np.sum(t["u"] ** 2))


BANDS = ("sprint", "mile", "middle", "long")
PRIOR_FEATURES = ["surf_idx", "distance_km", "first_turn_km", "field_size", "front_share", "mean_pref", "month_sin", "month_cos",
                  "is_maiden", "is_graded", "is_open"] + [f"band_{b}" for b in BANDS] \
    + [f"track_{i:02d}" for i in range(1, 11)] + [f"going_{g}" for g in (1, 2, 3, 4)]
BASE_FEATURES = ["surf_idx"] + [f"band_{b}" for b in BANDS]


def prior_design(race: pd.DataFrame, field_stats: pd.DataFrame, scenario: Optional[int]) -> pd.DataFrame:
    """レース単位の設計行列。scenario(1..4)を渡すとその馬場、None なら確定馬場(条件付き評価・学習用)。"""
    d = race[["race_id", "date", "track", "surf_idx", "distance_m", "first_turn_m", "field_size", "going", "class_label"]].merge(
        field_stats, on="race_id", how="left")
    out = pd.DataFrame({"race_id": d["race_id"].to_numpy()})
    out["surf_idx"] = d["surf_idx"].to_numpy()
    out["distance_km"] = d["distance_m"].to_numpy() / 1000.0
    out["first_turn_km"] = d["first_turn_m"].fillna(d["first_turn_m"].median()).to_numpy() / 1000.0
    out["field_size"] = d["field_size"].to_numpy()
    out["front_share"] = d["front_share"].fillna(0.2).to_numpy()
    out["mean_pref"] = d["mean_pref"].fillna(0.5).to_numpy()
    month = pd.to_datetime(d["date"]).dt.month.to_numpy()
    out["month_sin"], out["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    label = d["class_label"].astype(str)
    out["is_maiden"] = label.isin(["maiden", "newcomer"]).astype(float).to_numpy()
    out["is_graded"] = label.isin(["g1", "g2", "g3"]).astype(float).to_numpy()
    out["is_open"] = label.isin(["open", "listed"]).astype(float).to_numpy()
    band = distance_band_name(d["distance_m"])
    for b in BANDS:
        out[f"band_{b}"] = (band == b).astype(float).to_numpy()
    for i in range(1, 11):
        out[f"track_{i:02d}"] = (d["track"].astype(str) == f"{i:02d}").astype(float).to_numpy()
    going = d["going"].to_numpy() if scenario is None else np.full(len(d), scenario)
    for g in (1, 2, 3, 4):
        out[f"going_{g}"] = (going == g).astype(float)
    return out


def race_field_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """出走馬構成(過去走だけの pref から)。frame: race_id, pref, field_size。"""
    g = frame.assign(front=(frame["pref"] < 0.30).astype(float)).groupby("race_id")
    out = pd.DataFrame({"front_share": g["front"].sum() / g["field_size"].first(), "mean_pref": g["pref"].mean()})
    return out.reset_index()


def _proba(model: LogisticRegression, scaler: StandardScaler, frame: pd.DataFrame, cols) -> np.ndarray:
    p = np.zeros((len(frame), len(CLASSES)))
    p[:, list(model.classes_)] = model.predict_proba(scaler.transform(frame[cols]))
    return p


def fit_predict_prior(race: pd.DataFrame, field_stats: pd.DataFrame, first_train_month: str = "2017-01-01",
                      refit_months: int = 3, min_races: int = 3000, c: float = 0.5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """四半期ごと(その月初より前のレースだけで学習)に多項ロジットを再学習し、各レースの P(k) を
    確定馬場(`p_*`)と馬場シナリオ1〜4(`p{g}_*`)で出す。判定不能レース(furlong_class=NaN)は学習に使わない。
    戻り値: (race_id × p_*/p{g}_*, 比較用の基準(芝ダ×距離帯のみ)確率 `pb_*`)。"""
    race = race.reset_index(drop=True)
    month = pd.to_datetime(race["date"]).dt.to_period("M").dt.start_time
    design = prior_design(race, field_stats, None)
    scen = {g: prior_design(race, field_stats, g) for g in (1, 2, 3, 4)}
    label = race["furlong_class"].map({c_: i for i, c_ in enumerate(CLASSES)})
    out = pd.DataFrame(np.nan, index=race.index,
                       columns=[f"p_{c_}" for c_ in CLASSES] + [f"p{g}_{c_}" for g in range(1, 5) for c_ in CLASSES])
    base = pd.DataFrame(np.nan, index=race.index, columns=[f"pb_{c_}" for c_ in CLASSES])
    starts = pd.date_range(first_train_month, month.max(), freq=f"{refit_months}MS")
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else month.max() + pd.offsets.MonthBegin(1)
        train = ((month < start) & label.notna()).to_numpy()
        target = ((month >= start) & (month < end)).to_numpy()
        if train.sum() < min_races or not target.any():
            continue
        y = label[train].astype(int).to_numpy()
        scaler = StandardScaler().fit(design.loc[train, PRIOR_FEATURES])
        model = LogisticRegression(C=c, max_iter=400).fit(scaler.transform(design.loc[train, PRIOR_FEATURES]), y)
        out.loc[target, [f"p_{c_}" for c_ in CLASSES]] = _proba(model, scaler, design.loc[target], PRIOR_FEATURES)
        for g in (1, 2, 3, 4):
            out.loc[target, [f"p{g}_{c_}" for c_ in CLASSES]] = _proba(model, scaler, scen[g].loc[target], PRIOR_FEATURES)
        scaler_b = StandardScaler().fit(design.loc[train, BASE_FEATURES])
        model_b = LogisticRegression(C=c, max_iter=400).fit(scaler_b.transform(design.loc[train, BASE_FEATURES]), y)
        base.loc[target] = _proba(model_b, scaler_b, design.loc[target], BASE_FEATURES)
    return pd.concat([race[["race_id"]], out], axis=1), pd.concat([race[["race_id"]], base], axis=1)


def expected_aptitude(apt: pd.DataFrame, prior: pd.DataFrame, scenario: Optional[int] = None) -> pd.DataFrame:
    """Σ_k P(k)·apt_k とその不確実性。scenario=None は確定馬場の確率(条件付き評価)、1..4 は馬場シナリオ。"""
    prefix = "p_" if scenario is None else f"p{scenario}_"
    merged = apt.merge(prior[["race_id"] + [f"{prefix}{c}" for c in CLASSES]], on="race_id", how="left")
    p = merged[[f"{prefix}{c}" for c in CLASSES]].to_numpy(dtype=float)
    a = merged[[f"v3_apt_{c}" for c in CLASSES]].to_numpy(dtype=float)
    se = merged[[f"v3_apt_{c}_se" for c in CLASSES]].to_numpy(dtype=float)
    out = merged[["race_id", "horse_id"]].copy()
    out["v3_apt_ev"] = (p * a).sum(axis=1)
    out["v3_apt_ev_se"] = np.sqrt(((p * se) ** 2).sum(axis=1))
    out["v3_p_decel"] = p[:, CLASSES.index("decel")]
    lengths = np.array([2.0, 3.0, 4.0, 5.5, 0.0])
    out["v3_exp_furlongs"] = (p * lengths).sum(axis=1)
    out.loc[~np.isfinite(p).all(axis=1), ["v3_apt_ev", "v3_apt_ev_se", "v3_p_decel", "v3_exp_furlongs"]] = np.nan
    return out
