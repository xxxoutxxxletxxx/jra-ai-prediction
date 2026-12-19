"""地方・海外の走歴を能力評価へ入れる別チャネル。

地方時計は従来どおりJRA尺度へ換算する。海外走は、時計を開催地・芝ダート・距離・馬場ごとの過去時計に
標準化し、G1勝利と香港・ドバイでの好成績を別の特徴量として渡す。海外G1の勝利は日本G1と同じ格とする。
2・3着は着差に応じて控えめに評価し、4着以下の敗戦時計は能力評価に使わない。
海外賞金や公式レーティングはローカルDBに無いため、推測で補完しない。
全特徴量は対象日より前の走だけから作り、時計の標本数は信頼度として併記する。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from raceverse.adapters.race_data import RACE_KEY, make_race_id, parse_msst, surface_from_track_code
from raceverse.config import DEFAULT_DB
from raceverse.review.stats import month_start, past_only_moments
from raceverse.v3.data import FIG_CLIP, day_numbers

LOCAL_OMEGA = 0.5
MIN_REF_RUNS = 300
MIN_PAIRS = 300
PAIR_WINDOW_DAYS = 150
HALF_LIFE_DAYS = 90.0
K_PROFILE = 1.0
INTL_TIME_MIN_EXACT_REF = 20
INTL_TIME_MIN_VENUE_REF = 40
INTL_HALF_LIFE_DAYS = 730.0
INTL_GRADE_WEIGHT = {"A": 1.0, "B": 0.7, "C": 0.45, "L": 0.25}
HK_DUBAI_VENUES = {"G0", "C7"}
LOCAL_GRADE_HALF_LIFE_DAYS = 365.0
LOCAL_GRADE_SHADOW_COLUMNS = [
    "v3_local_grade_form",
    "v3_local_grade_clock_z",
    "v3_local_grade_runs",
]
NON_JRA_DIRT_GRADE_SHADOW_COLUMNS = [
    "v3_non_jra_dirt_grade_form",
    "v3_non_jra_dirt_grade_best",
    "v3_non_jra_dirt_grade_runs",
]


def _international_place_weight(finish: int, margin_s: float) -> float:
    if finish == 1:
        return 1.0 + 0.15 * (1.0 - np.exp(-max(margin_s, 0.0))) if np.isfinite(margin_s) else 1.0
    base = {2: 0.25, 3: 0.10}.get(finish, 0.0)
    if base == 0.0:
        return 0.0
    if not np.isfinite(margin_s):
        return base * 0.4
    return base * np.exp(-max(margin_s, 0.0))


def load_external_runs(db_path: Path = DEFAULT_DB, min_year: int = 2015) -> pd.DataFrame:
    """headDataKubun A(地方)・B(海外)の出走。馬IDが 0000000000(海外の一部)は除く。"""
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        ra = pd.read_sql_query(
            f"SELECT {', '.join(RACE_KEY)}, headDataKubun AS kubun, Kyori, TrackCD, GradeCD, RaceInfoHondai, "
            "TenkoBabaSibaBabaCD, TenkoBabaDirtBabaCD, SyussoTosu "
            f"FROM NL_RA_RACE WHERE headDataKubun IN ('A','B') AND idYear >= '{int(min_year)}'", connection)
        se = pd.read_sql_query(
            f"SELECT {', '.join(RACE_KEY)}, KettoNum, KakuteiJyuni, Time, TimeDiff FROM NL_SE_RACE_UMA "
            f"WHERE headDataKubun IN ('A','B') AND idYear >= '{int(min_year)}'", connection)
    finally:
        connection.close()
    for frame in (ra, se):
        frame["race_id"] = make_race_id(frame)
    ra = ra.drop_duplicates("race_id", keep="last")
    se = se.drop_duplicates(["race_id", "KettoNum"], keep="last")
    se = se[(se["KettoNum"].astype(str) != "0000000000") & se["KettoNum"].notna()]
    out = se.merge(ra.drop(columns=RACE_KEY), on="race_id", how="inner")
    out["horse_id"] = out["KettoNum"].astype(str)
    out["date"] = pd.to_datetime(out["idYear"] + out["idMonthDay"], format="%Y%m%d", errors="coerce")
    out["jyo"] = out["idJyoCD"].astype(str)
    out["surface"] = surface_from_track_code(out["TrackCD"])
    out["distance_m"] = pd.to_numeric(out["Kyori"], errors="coerce")
    out["grade_code"] = out["GradeCD"].fillna("").astype(str).str.strip().str.upper()
    out["race_name"] = out["RaceInfoHondai"].fillna("").astype(str).str.strip()
    turf = pd.to_numeric(out["TenkoBabaSibaBabaCD"], errors="coerce")
    dirt = pd.to_numeric(out["TenkoBabaDirtBabaCD"], errors="coerce")
    out["going"] = np.where(out["surface"] == "turf", turf, dirt)
    out["time_s"] = parse_msst(out["Time"])
    out["finish"] = pd.to_numeric(out["KakuteiJyuni"], errors="coerce")
    time_diff_s = pd.to_numeric(out["TimeDiff"], errors="coerce") / 10.0
    out["margin_s"] = time_diff_s.where((out["finish"] > 1) & (time_diff_s >= 0))
    runner_up_margin = out.loc[out["finish"] == 2].groupby("race_id")["margin_s"].min()
    winner_mask = out["finish"] == 1
    out.loc[winner_mask, "margin_s"] = out.loc[winner_mask, "race_id"].map(runner_up_margin)
    out["overseas"] = out["kubun"] == "B"
    out["field_size"] = pd.to_numeric(out["SyussoTosu"], errors="coerce")
    keep = ["race_id", "horse_id", "date", "kubun", "overseas", "jyo", "surface", "distance_m", "going",
            "time_s", "finish", "margin_s", "grade_code", "race_name", "field_size"]
    return out[out["date"].notna()][keep].reset_index(drop=True)


def add_time_z(ext: pd.DataFrame) -> pd.DataFrame:
    """走ごとの時計z(正=速い)。全基準は対象月より前の結果だけを使う。"""
    ext = ext.copy()
    valid = (ext["time_s"] > 0) & (ext["finish"] > 0) & ext["surface"].isin(["turf", "dirt"]) & (ext["distance_m"] > 0)
    ext["going_cls"] = np.where(ext["going"] == 1, "firm", np.where(ext["going"] >= 2, "wet", "unk"))
    keys = ["jyo", "surface", "distance_m", "going_cls"]
    work = ext[keys + ["date", "time_s"]].copy()
    work["time_s"] = work["time_s"].where(valid)
    moments = past_only_moments(work, keys, work["date"], "time_s")
    sd = np.sqrt(moments["var"].to_numpy())
    ok = valid.to_numpy() & (moments["n"].to_numpy() >= MIN_REF_RUNS) & (sd > 0) & (ext["going_cls"] != "unk").to_numpy()
    z = (moments["mean"].to_numpy() - ext["time_s"].to_numpy()) / np.where(sd > 0, sd, 1.0)
    ext["time_z"] = np.where(ok, np.clip(z, -4, 4), np.nan)
    ext["ref_n"] = moments["n"].to_numpy()

    ext["intl_time_z"] = np.nan
    ext["intl_time_ref_n"] = 0.0
    is_overseas = ext["overseas"].fillna(False).to_numpy(dtype=bool)
    intl_valid = valid.to_numpy() & is_overseas & (ext["going_cls"] != "unk").to_numpy()
    exact_keys = ["jyo", "surface", "distance_m", "going_cls"]
    exact_work = ext[exact_keys + ["date", "time_s"]].copy()
    exact_work["time_s"] = exact_work["time_s"].where(intl_valid)
    exact = past_only_moments(exact_work, exact_keys, exact_work["date"], "time_s")
    exact_sd = np.sqrt(exact["var"].to_numpy())
    exact_n = exact["n"].to_numpy()
    exact_ok = intl_valid & (exact_n >= INTL_TIME_MIN_EXACT_REF) & (exact_sd > 0)

    venue_work = ext[["jyo", "surface", "going_cls", "date", "time_s", "distance_m"]].copy()
    pace_s_per_km = pd.to_numeric(venue_work["time_s"], errors="coerce") * 1000.0 / pd.to_numeric(
        venue_work["distance_m"], errors="coerce"
    )
    venue_work["pace_s_per_km"] = pace_s_per_km.where(intl_valid)
    venue_keys = ["jyo", "surface", "going_cls"]
    venue = past_only_moments(venue_work, venue_keys, venue_work["date"], "pace_s_per_km")
    venue_sd = np.sqrt(venue["var"].to_numpy())
    venue_n = venue["n"].to_numpy()
    venue_ok = intl_valid & ~exact_ok & (venue_n >= INTL_TIME_MIN_VENUE_REF) & (venue_sd > 0)

    intl_z = np.full(len(ext), np.nan)
    intl_ref_n = np.zeros(len(ext), dtype=float)
    exact_z = (exact["mean"].to_numpy() - ext["time_s"].to_numpy()) / np.where(exact_sd > 0, exact_sd, 1.0)
    venue_z = (venue["mean"].to_numpy() - pace_s_per_km.to_numpy()) / np.where(venue_sd > 0, venue_sd, 1.0)
    intl_z[exact_ok] = exact_z[exact_ok]
    intl_ref_n[exact_ok] = exact_n[exact_ok]
    intl_z[venue_ok] = venue_z[venue_ok]
    intl_ref_n[venue_ok] = venue_n[venue_ok]
    ext["intl_time_z"] = np.clip(intl_z, -4, 4)
    ext["intl_time_ref_n"] = intl_ref_n
    return ext


def local_grade_shadow_features(
    runs: pd.DataFrame,
    ext: pd.DataFrame,
    half_life_days: float = LOCAL_GRADE_HALF_LIFE_DAYS,
) -> pd.DataFrame:
    """Build leakage-safe class and clock features from prior NAR graded races only."""
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    required_runs = {"race_id", "horse_id", "date"}
    required_ext = {
        "horse_id", "date", "overseas", "grade_code", "finish", "field_size", "time_z",
    }
    missing_runs, missing_ext = required_runs - set(runs), required_ext - set(ext)
    if missing_runs or missing_ext:
        raise ValueError(
            f"Missing local-grade feature inputs: runs={sorted(missing_runs)}, ext={sorted(missing_ext)}"
        )

    local = ext[
        ~ext["overseas"].fillna(False).astype(bool)
        & ext["grade_code"].fillna("").astype(str).str.strip().str.upper().isin({"A", "B", "C"})
    ].copy()
    local["grade_level"] = local["grade_code"].astype(str).str.strip().str.upper().map(
        {"A": 3.0, "B": 2.0, "C": 1.0}
    )
    local["finish"] = pd.to_numeric(local["finish"], errors="coerce")
    local["field_size"] = pd.to_numeric(local["field_size"], errors="coerce")
    local["time_z"] = pd.to_numeric(local["time_z"], errors="coerce")
    local["date"] = pd.to_datetime(local["date"], errors="coerce")
    local = local[local["date"].notna()]
    local_by_horse = {
        horse: group.sort_values("date", kind="stable")
        for horse, group in local.groupby("horse_id", sort=False)
    }

    runs = runs.reset_index(drop=True)
    dates = pd.to_datetime(runs["date"], errors="coerce")
    run_days = dates.to_numpy(dtype="datetime64[D]").astype("int64")
    values = np.zeros((len(runs), len(LOCAL_GRADE_SHADOW_COLUMNS)), dtype=float)
    for horse, indexes in runs.groupby("horse_id", sort=False).indices.items():
        history = local_by_horse.get(horse)
        if history is None:
            continue
        history_days = history["date"].to_numpy(dtype="datetime64[D]").astype("int64")
        grade_level = history["grade_level"].to_numpy(dtype=float)
        finish = history["finish"].to_numpy(dtype=float)
        field_size = history["field_size"].to_numpy(dtype=float)
        time_z = history["time_z"].to_numpy(dtype=float)

        for index in indexes:
            prior = history_days < run_days[index]
            if not prior.any():
                continue
            prior_indexes = np.flatnonzero(prior)
            ages = run_days[index] - history_days[prior_indexes]
            recency = 0.5 ** (ages / half_life_days)
            valid_finish = (
                np.isfinite(finish[prior_indexes])
                & (finish[prior_indexes] > 0)
                & np.isfinite(field_size[prior_indexes])
                & (field_size[prior_indexes] >= finish[prior_indexes])
            )
            if valid_finish.any():
                result_indexes = prior_indexes[valid_finish]
                result_recency = recency[valid_finish]
                place_fraction = (
                    field_size[result_indexes] - finish[result_indexes] + 1.0
                ) / field_size[result_indexes]
                class_result = grade_level[result_indexes] * place_fraction
                values[index, 0] = float(
                    np.average(class_result, weights=result_recency)
                )
                values[index, 2] = float(np.log1p(len(result_indexes)))

            valid_clock = np.isfinite(time_z[prior_indexes])
            if valid_clock.any():
                clock_indexes = prior_indexes[valid_clock]
                clock_weights = grade_level[clock_indexes] * recency[valid_clock]
                if clock_weights.sum() > 0:
                    values[index, 1] = float(
                        np.average(time_z[clock_indexes], weights=clock_weights)
                    )

    result = runs[["race_id", "horse_id"]].copy()
    for column_index, column in enumerate(LOCAL_GRADE_SHADOW_COLUMNS):
        result[column] = values[:, column_index]
    return result


def non_jra_dirt_grade_shadow_features(
    runs: pd.DataFrame,
    ext: pd.DataFrame,
    half_life_days: float = LOCAL_GRADE_HALF_LIFE_DAYS,
) -> pd.DataFrame:
    """Build past-only form from graded non-JRA dirt races, including win margins."""
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    required_runs = {"race_id", "horse_id", "date"}
    required_ext = {
        "horse_id", "date", "surface", "grade_code", "finish", "margin_s",
    }
    missing_runs, missing_ext = required_runs - set(runs), required_ext - set(ext)
    if missing_runs or missing_ext:
        raise ValueError(
            f"Missing non-JRA dirt-grade inputs: runs={sorted(missing_runs)}, ext={sorted(missing_ext)}"
        )

    graded_dirt = ext[
        ext["surface"].astype(str).str.lower().eq("dirt")
        & ext["grade_code"].fillna("").astype(str).str.strip().str.upper().isin({"A", "B", "C"})
    ].copy()
    graded_dirt["grade_weight"] = graded_dirt["grade_code"].astype(str).str.strip().str.upper().map(
        INTL_GRADE_WEIGHT
    )
    graded_dirt["finish"] = pd.to_numeric(graded_dirt["finish"], errors="coerce")
    graded_dirt["margin_s"] = pd.to_numeric(graded_dirt["margin_s"], errors="coerce")
    graded_dirt["date"] = pd.to_datetime(graded_dirt["date"], errors="coerce")
    graded_dirt = graded_dirt[graded_dirt["date"].notna()]
    graded_by_horse = {
        horse: group.sort_values("date", kind="stable")
        for horse, group in graded_dirt.groupby("horse_id", sort=False)
    }

    runs = runs.reset_index(drop=True)
    dates = pd.to_datetime(runs["date"], errors="coerce")
    run_days = dates.to_numpy(dtype="datetime64[D]").astype("int64")
    values = np.zeros((len(runs), len(NON_JRA_DIRT_GRADE_SHADOW_COLUMNS)), dtype=float)
    if {"surface", "class_label"}.issubset(runs.columns):
        target = (
            runs["surface"].astype(str).str.lower().eq("dirt")
            & runs["class_label"].astype(str).str.lower().isin({"g1", "g2", "g3"})
        )
    else:
        target = pd.Series(True, index=runs.index)
    for horse, indexes in runs.groupby("horse_id", sort=False).indices.items():
        indexes = indexes[target.iloc[indexes].to_numpy()]
        if not len(indexes):
            continue
        history = graded_by_horse.get(horse)
        if history is None:
            continue
        history_days = history["date"].to_numpy(dtype="datetime64[D]").astype("int64")
        grade_weight = history["grade_weight"].to_numpy(dtype=float)
        finish = history["finish"].to_numpy(dtype=float)
        margin_s = history["margin_s"].to_numpy(dtype=float)

        for index in indexes:
            prior = history_days < run_days[index]
            if not prior.any():
                continue
            prior_indexes = np.flatnonzero(prior)
            valid = np.isfinite(finish[prior_indexes]) & (finish[prior_indexes] > 0)
            if not valid.any():
                continue
            result_indexes = prior_indexes[valid]
            ages = run_days[index] - history_days[result_indexes]
            recency = 0.5 ** (ages / half_life_days)
            achievements = np.array([
                grade_weight[result_index]
                * _international_place_weight(int(finish[result_index]), margin_s[result_index])
                for result_index in result_indexes
            ])
            values[index, 0] = float(np.average(achievements, weights=recency))
            values[index, 1] = float(np.max(achievements * recency))
            values[index, 2] = float(np.log1p(len(result_indexes)))

    result = runs[["race_id", "horse_id"]].copy()
    for column_index, column in enumerate(NON_JRA_DIRT_GRADE_SHADOW_COLUMNS):
        result[column] = values[:, column_index]
    return result


def monthly_calibration(ext: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """月ごとの換算係数(a, b, n)。ペア=(地方走 e, 同じ馬のその後150日以内で最初のJRA走 j)。回帰: fig_j = a + b z_e。
    月 m の係数は、JRA走 j の日付が m より前の月のペアだけで推定する(未来を使わない)。標本不足の月は NaN。"""
    left = ext[ext["time_z"].notna() & ~ext["overseas"]][["horse_id", "date", "time_z"]].sort_values("date")
    right = runs[runs["fig"].notna()][["horse_id", "date", "fig"]].sort_values("date").rename(columns={"date": "jra_date"})
    pairs = pd.merge_asof(left, right, left_on="date", right_on="jra_date", by="horse_id", direction="forward",
                          tolerance=pd.Timedelta(days=PAIR_WINDOW_DAYS), allow_exact_matches=False).dropna(subset=["fig"])
    pairs["m"] = month_start(pairs["jra_date"])
    agg = pairs.assign(x=pairs["time_z"], y=pairs["fig"]).assign(xx=lambda d: d.x * d.x, xy=lambda d: d.x * d.y, n=1.0) \
        .groupby("m")[["n", "x", "y", "xx", "xy"]].sum().sort_index()
    months = pd.period_range(runs["date"].min(), runs["date"].max(), freq="M").to_timestamp()
    # 月 m の係数は m より前の月の累積。ペアの無い月は直前の累積を持ち越す
    prev = agg.cumsum().reindex(months).ffill().fillna(0.0).shift(1).fillna(0.0)
    n = prev["n"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_x, mean_y = prev["x"] / n, prev["y"] / n
        var_x = prev["xx"] / n - mean_x ** 2
        b = (prev["xy"] / n - mean_x * mean_y) / var_x
        a = mean_y - b * mean_x
    ok = (n >= MIN_PAIRS) & (var_x > 0)
    out = pd.DataFrame({"month": months, "a": np.where(ok, a, np.nan), "b": np.where(ok, b, np.nan), "pairs": n})
    return out


def profile_with_external(runs: pd.DataFrame, ext: pd.DataFrame, calibration: pd.DataFrame,
                          omega: float = LOCAL_OMEGA, half_life: float = HALF_LIFE_DAYS, k: float = K_PROFILE,
                          include_local_grade_shadow: bool = False,
                          include_non_jra_dirt_grade_shadow: bool = False) -> pd.DataFrame:
    """JRA走ごとに、直前までのJRA走+地方走(換算値×ω)から基礎能力を再推定する。
    事前平均は既存プロファイルから復元する: est = n/(n+k) obs + k/(n+k) prior  →  prior = (est (n+k) - n obs)/k。
    戻り値: race_id, horse_id, v3_base_ability_ext, v3_ext_weight(寄与した地方走の重み合計), v3_ext_runs(寄与走数),
    v3_ext_last3(直近3走=JRA+地方・海外すべて のうち地方・海外の本数), v3_ext_gap(ext - 既存の基礎能力)。"""
    cal = calibration.set_index("month")
    runs = runs.reset_index(drop=True)
    n_runs = len(runs)
    est_ext = np.full(n_runs, np.nan)
    ext_w = np.zeros(n_runs)
    ext_cnt = np.zeros(n_runs)
    last3 = np.zeros(n_runs)
    intl_g1_score = np.zeros(n_runs)
    intl_g1_wins = np.zeros(n_runs)
    intl_hk_dubai_score = np.zeros(n_runs)
    intl_best_time_z = np.zeros(n_runs)
    intl_time_ref_n = np.zeros(n_runs)
    intl_runs = np.zeros(n_runs)
    ext_by_horse = {h: g for h, g in ext.groupby("horse_id", sort=False)}
    fig_all = runs["fig"].to_numpy(dtype=float)
    est = runs["base_ability_seconds"].to_numpy(dtype=float)
    n_eff = runs["effective_race_count"].to_numpy(dtype=float)
    obs = runs["observed_skill_seconds"].to_numpy(dtype=float)
    days_all = day_numbers(runs["date"])
    months_all = month_start(runs["date"]).to_numpy()
    cal_a, cal_b = cal["a"], cal["b"]
    for horse, index in runs.groupby("horse_id", sort=False).indices.items():
        g = ext_by_horse.get(horse)
        if g is None:
            continue
        e_day = day_numbers(g["date"])
        e_z = g["time_z"].to_numpy(dtype=float)
        e_use = np.isfinite(e_z) & ~g["overseas"].to_numpy()
        e_overseas = g["overseas"].fillna(False).to_numpy(dtype=bool)
        grade = g["grade_code"].fillna("").astype(str).str.strip().str.upper().to_numpy() if "grade_code" in g else np.full(len(g), "")
        finish = (
            pd.to_numeric(g["finish"], errors="coerce").to_numpy(dtype=float)
            if "finish" in g else np.full(len(g), np.nan)
        )
        margin_s = (
            pd.to_numeric(g["margin_s"], errors="coerce").to_numpy(dtype=float)
            if "margin_s" in g else np.full(len(g), np.nan)
        )
        intl_time_z = pd.to_numeric(g.get("intl_time_z", np.nan), errors="coerce")
        if not isinstance(intl_time_z, pd.Series):
            intl_time_z = pd.Series(intl_time_z, index=g.index)
        intl_time_z = intl_time_z.to_numpy(dtype=float)
        intl_time_support = pd.to_numeric(g.get("intl_time_ref_n", 0.0), errors="coerce")
        if not isinstance(intl_time_support, pd.Series):
            intl_time_support = pd.Series(intl_time_support, index=g.index)
        intl_time_support = intl_time_support.fillna(0.0).to_numpy(dtype=float)
        venue = g["jyo"].astype(str).to_numpy() if "jyo" in g else np.full(len(g), "")
        for pos in index:
            before = e_day < days_all[pos]
            if not before.any():
                continue
            # 直近3走(JRA+地方・海外すべて)のうち地方・海外の本数(JRA走は同じ馬の直前の走)
            jra_prev = index[days_all[index] < days_all[pos]]
            all_days = np.concatenate([days_all[jra_prev], e_day[before]])
            all_ext = np.concatenate([np.zeros(len(jra_prev)), np.ones(before.sum())])
            if len(all_days):
                last3[pos] = all_ext[np.argsort(-all_days, kind="stable")[:3]].sum()
            intl_idx = np.flatnonzero(before & e_overseas & np.isfinite(finish) & (finish > 0))
            if len(intl_idx):
                ages = np.maximum(0.0, days_all[pos] - e_day[intl_idx])
                recency = 0.5 ** (ages / INTL_HALF_LIFE_DAYS)
                grade_weight = np.array([INTL_GRADE_WEIGHT.get(grade[i], 0.0) for i in intl_idx])
                place_weight = np.array([
                    _international_place_weight(int(finish[i]), margin_s[i])
                    for i in intl_idx
                ])
                achievement = grade_weight * place_weight * recency
                g1_mask = grade[intl_idx] == "A"
                if g1_mask.any():
                    intl_g1_score[pos] = achievement[g1_mask].max()
                    intl_g1_wins[pos] = np.sum((finish[intl_idx[g1_mask]] == 1) * recency[g1_mask])
                hk_dubai_mask = np.isin(venue[intl_idx], tuple(HK_DUBAI_VENUES))
                if hk_dubai_mask.any():
                    intl_hk_dubai_score[pos] = achievement[hk_dubai_mask].max()
                time_mask = (
                    np.isfinite(intl_time_z[intl_idx])
                    & (finish[intl_idx] <= 3)
                    & (intl_time_z[intl_idx] > 0)
                )
                if time_mask.any():
                    weighted_time = intl_time_z[intl_idx[time_mask]] * recency[time_mask]
                    best = int(np.argmax(weighted_time))
                    intl_best_time_z[pos] = weighted_time[best]
                    intl_time_ref_n[pos] = intl_time_support[intl_idx[time_mask][best]]
                intl_runs[pos] = len(intl_idx)
            use = before & e_use
            a, b = cal_a.get(months_all[pos], np.nan), cal_b.get(months_all[pos], np.nan)
            if not use.any() or not np.isfinite(a):
                continue
            f_ext = np.clip(a + b * e_z[use], *FIG_CLIP)
            w_ext = omega * 0.5 ** ((days_all[pos] - e_day[use]) / half_life)
            # JRA側: 同じ馬の直前までの走(同日・未来を除く)
            past = jra_prev[np.isfinite(fig_all[jra_prev])]
            w_jra = 0.5 ** ((days_all[pos] - days_all[past]) / half_life)
            values = np.concatenate([fig_all[past], f_ext])
            weights = np.concatenate([w_jra, w_ext])
            total = weights.sum()
            n_new = total ** 2 / np.sum(weights ** 2)
            observed = float(np.sum(values * weights) / total)
            if n_eff[pos] > 0 and np.isfinite(obs[pos]):
                prior = (est[pos] * (n_eff[pos] + k) - n_eff[pos] * obs[pos]) / k
            else:
                prior = est[pos]
            est_ext[pos] = n_new / (n_new + k) * observed + k / (n_new + k) * prior
            ext_w[pos] = w_ext.sum()
            ext_cnt[pos] = use.sum()
    out = runs[["race_id", "horse_id"]].copy()
    out["v3_base_ability_ext"] = np.where(np.isfinite(est_ext), est_ext, est)
    out["v3_ext_weight"] = ext_w
    out["v3_ext_runs"] = ext_cnt
    out["v3_ext_last3"] = last3
    out["v3_ext_gap"] = out["v3_base_ability_ext"] - est
    out["v3_intl_g1_score"] = intl_g1_score
    out["v3_intl_g1_win_count"] = intl_g1_wins
    out["v3_intl_hk_dubai_score"] = intl_hk_dubai_score
    out["v3_intl_best_time_z"] = intl_best_time_z
    out["v3_intl_time_ref_n"] = intl_time_ref_n
    out["v3_intl_runs"] = intl_runs
    if include_local_grade_shadow:
        out = out.merge(
            local_grade_shadow_features(runs, ext),
            on=["race_id", "horse_id"],
            how="left",
            validate="one_to_one",
        )
    if include_non_jra_dirt_grade_shadow:
        out = out.merge(
            non_jra_dirt_grade_shadow_features(runs, ext),
            on=["race_id", "horse_id"],
            how="left",
            validate="one_to_one",
        )
    return out
