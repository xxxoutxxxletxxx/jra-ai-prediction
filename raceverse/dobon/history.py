"""履歴ベースの as-of 特徴(去勢明け・骨折明け(代理)・競馬場替わり・芝ダ替わり・ダート内枠・馬番・持ちタイム・急昇格)。

行は馬ごとに日付順に並べてあり、「その行より前の走」だけを使う(同じ馬は1日に1走)。出馬表の行は結果が無いので、
その行自身は以降のどの行にも使われない。成績は相対着順 rel = (着順-1)/(頭数-1)(0=1着, 1=最下位, 頭数5以上の完走のみ)で表し、
少数標本は階層縮小する: 条件別の平均を全体平均へ、全体平均を 0.5 へ(K=3)。gap は「条件別 - 全体」(正=その条件で成績が悪い)。
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

K_SHRINK = 3.0
K_COURSE = 30.0
MIN_FIELD = 5
LONG_LAYOFF_DAYS = 150
FIG_CLIP = (-8.0, 6.0)
COND_DISTANCE_M = 200
FIG_LOOKBACK_DAYS = 1095
SHORT_Z = -1.0
STRONG_WIN_MARGIN_S = 0.5
DAY_KEY = 1 << 17
_EPOCH = np.datetime64("1970-01-01")


def day_number(dates: pd.Series) -> np.ndarray:
    return ((dates.to_numpy().astype("datetime64[D]") - _EPOCH) / np.timedelta64(1, "D")).astype(np.int64)


def distance_band(distance_m: pd.Series) -> pd.Series:
    return pd.cut(distance_m, [0, 1300, 1700, 2100, 10_000], labels=["sprint", "mile", "middle", "long"]).astype(str)


def asof_cumulative(history: pd.DataFrame, query: pd.DataFrame, keys: Sequence[str], values: Sequence[str]) -> pd.DataFrame:
    """query の各行について、同じ keys の「日付が厳密に前」の history の values の累計を返す(無ければ0)。"""
    keys, values = list(keys), list(values)
    agg = history.groupby(keys + ["date"], sort=False)[values].sum().reset_index().sort_values("date", kind="stable")
    agg[values] = agg.groupby(keys, sort=False)[values].cumsum()
    left = query[keys + ["date"]].copy()
    left["_row"] = np.arange(len(left))
    merged = pd.merge_asof(left.sort_values("date", kind="stable"), agg, on="date", by=keys, allow_exact_matches=False)
    return merged.sort_values("_row")[values].fillna(0.0).set_index(query.index)


def shrink(total: np.ndarray, count: np.ndarray, prior: np.ndarray, k: float) -> np.ndarray:
    return (total + k * prior) / (count + k)


def prior_cumulative(values: pd.Series, groups: Sequence[pd.Series]) -> np.ndarray:
    """同じグループの「自分より前の行」の合計。行はグループ内で日付順。"""
    cumulative = values.groupby(list(groups), sort=False).cumsum()
    return (cumulative - values).to_numpy(dtype=float)


def add_relative_finish(runs: pd.DataFrame) -> pd.DataFrame:
    out = runs.copy()
    valid = (out["finish"] > 0) & (out["field_size"] >= MIN_FIELD)
    out["rel"] = np.where(valid, (out["finish"] - 1) / (out["field_size"] - 1).clip(lower=1), np.nan)
    out["gate_pos"] = ((out["umaban"] - 1) / (out["field_size"] - 1).clip(lower=1)).clip(0, 1)
    return out


def margin_table(runs: pd.DataFrame) -> pd.Series:
    """レースごとの勝ち馬の着差(秒) = 2着の走破時計 - 勝ち馬の走破時計。同着1着は0。"""
    done = runs[(runs["finish"] > 0) & runs["time_sec"].notna()]
    first = done[done["finish"] == 1].groupby("race_id")["time_sec"].agg(["min", "size"])
    second = done[done["finish"] == 2].groupby("race_id")["time_sec"].min()
    margin = (second.reindex(first.index) - first["min"]).where(first["size"] == 1, 0.0)
    return margin.clip(lower=0.0)


def _best_figures(runs: pd.DataFrame, fig: np.ndarray) -> pd.DataFrame:
    """各走について、同じ芝ダ・距離±200mの過去(3年以内)の時計指数の最良と上位3走平均・件数。"""
    n = len(runs)
    best, best3, count = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n)
    surf = (runs["surface"] == "turf").to_numpy()
    dist = runs["distance_m"].to_numpy()
    day = day_number(runs["date"])
    for index in runs.groupby("horse_id", sort=False).indices.values():
        if len(index) < 2:
            continue
        f, s, d, t = fig[index], surf[index], dist[index], day[index]
        for i in range(1, len(index)):
            ok = (s[:i] == s[i]) & (np.abs(d[:i] - d[i]) <= COND_DISTANCE_M) & np.isfinite(f[:i]) & (t[i] - t[:i] <= FIG_LOOKBACK_DAYS)
            if ok.any():
                values = np.sort(f[:i][ok])[::-1]
                best[index[i]], best3[index[i]], count[index[i]] = values[0], values[:3].mean(), len(values)
    return pd.DataFrame({"best": best, "best3": best3, "n": count}, index=runs.index)


def _window_count(indicator: np.ndarray, hcode: np.ndarray, day: np.ndarray, days: int) -> np.ndarray:
    """各行について、同じ馬の自分より前・過去 days 日以内の行の indicator の合計。行は (馬, 日付) 順。"""
    key = hcode * DAY_KEY + day
    prefix = np.concatenate([[0.0], np.cumsum(indicator.astype(float))])
    lo = np.searchsorted(key, hcode * DAY_KEY + (day - days), side="left")
    return prefix[np.arange(len(key))] - prefix[lo]


def history_features(runs: pd.DataFrame, figures: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """runs: `data.load_runs` の出力(horse_id, date 順)。戻り値は runs と同じ index の特徴量。"""
    runs = add_relative_finish(runs)
    runs["class_label"] = runs["class_label"].fillna("unk")
    if not runs.sort_values(["horse_id", "date"], kind="stable").index.equals(runs.index):
        raise ValueError("runs must be sorted by horse_id and date")
    g = runs.groupby("horse_id", sort=False)
    horse = runs["horse_id"]
    out = pd.DataFrame(index=runs.index)
    n_prev = g.cumcount().to_numpy(dtype=float)
    days_since = (runs["date"] - g["date"].shift(1)).dt.days.to_numpy(dtype=float)
    has_rel = runs["rel"].notna().astype(float)
    rel0 = runs["rel"].fillna(0.0)
    all_sum, all_cnt = prior_cumulative(rel0, [horse]), prior_cumulative(has_rel, [horse])
    m_all = shrink(all_sum, all_cnt, 0.5, K_SHRINK)

    def conditional_gap(mask: pd.Series, groups: Sequence[pd.Series], parent=None):
        flag = mask.astype(float)
        total, count = prior_cumulative(rel0 * flag, groups), prior_cumulative(has_rel * flag, groups)
        mean = shrink(total, count, m_all if parent is None else parent, K_SHRINK)
        return mean, count

    # --- 競馬場替わり ---
    venue_mean, venue_n = conditional_gap(pd.Series(True, index=runs.index), [horse, runs["venue"]])
    venue_runs = prior_cumulative(pd.Series(1.0, index=runs.index), [horse, runs["venue"]])
    venue_surface_runs = prior_cumulative(pd.Series(1.0, index=runs.index), [horse, runs["venue"], runs["surface"]])
    max_venue = np.zeros(len(runs))
    for code in sorted(runs["venue"].unique()):
        count = prior_cumulative((runs["venue"] == code).astype(float), [horse])
        max_venue = np.maximum(max_venue, count)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["vn_n"], out["vn_n_surface"] = venue_runs, venue_surface_runs
        out["vn_share"] = np.where(n_prev > 0, venue_runs / n_prev, np.nan)
        out["vn_rel_gap"] = np.where(venue_n > 0, venue_mean - m_all, np.nan)
        out["vn_new"] = np.where(n_prev > 0, (venue_runs == 0).astype(float), np.nan)
        last_venue = g["venue"].shift(1)
        out["vn_last_same"] = np.where(last_venue.notna(), (last_venue == runs["venue"]).astype(float), np.nan)
        out["vn_single_other"] = np.where(n_prev >= 3, ((max_venue / n_prev >= 0.8) & (venue_runs < max_venue)).astype(float), np.nan)

    # --- 芝ダ替わり ---
    surface_mean, surface_n = conditional_gap(pd.Series(True, index=runs.index), [horse, runs["surface"]])
    surface_runs = prior_cumulative(pd.Series(1.0, index=runs.index), [horse, runs["surface"]])
    last_surface = [g["surface"].shift(lag) for lag in (1, 2, 3)]
    recent_same = pd.concat([(s == runs["surface"]).astype(float).where(s.notna()) for s in last_surface], axis=1).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["sf_n"] = surface_runs
        out["sf_share"] = np.where(n_prev > 0, surface_runs / n_prev, np.nan)
        out["sf_rel_gap"] = np.where(surface_n > 0, surface_mean - m_all, np.nan)
        out["sf_new"] = np.where(n_prev > 0, (surface_runs == 0).astype(float), np.nan)
        out["sf_switch"] = np.where(last_surface[0].notna(), (last_surface[0] != runs["surface"]).astype(float), np.nan)
    out["sf_last3_share"] = recent_same.to_numpy()

    # --- ダート内枠(砂被り) ---
    dirt = runs["surface"] == "dirt"
    inner, outer = runs["gate_pos"] <= 1 / 3, runs["gate_pos"] >= 2 / 3
    dirt_mean, dirt_n = conditional_gap(dirt, [horse])
    inner_mean, inner_n = conditional_gap(dirt & inner, [horse], parent=dirt_mean)
    outer_mean, outer_n = conditional_gap(dirt & outer, [horse], parent=dirt_mean)
    front = (runs["style"].isin([1, 2])).astype(float)
    front_n = prior_cumulative(front * dirt.astype(float), [horse])
    with np.errstate(divide="ignore", invalid="ignore"):
        front_share = np.where(dirt_n > 0, front_n / np.maximum(dirt_n, 1), np.nan)
    today_inner = (dirt & inner).to_numpy().astype(float)
    out["di_today"] = today_inner
    out["di_inner_n"], out["di_outer_n"] = inner_n, outer_n
    out["di_inner_rel"] = np.where(inner_n > 0, inner_mean, np.nan)
    out["di_outer_rel"] = np.where(outer_n > 0, outer_mean, np.nan)
    gap = np.where((inner_n > 0) | (outer_n > 0), inner_mean - outer_mean, np.nan)
    out["di_gap"] = gap
    out["di_penalty"] = today_inner * gap
    out["di_front_share"] = front_share
    out["di_today_x_nonfront"] = today_inner * (1.0 - front_share)

    # --- 枠・馬番(中京ダート13番以降など。コース別の馬番グループ成績の過去平均) ---
    runs["course"] = (runs["venue"] + "|" + runs["surface"] + "|" + runs["distance_m"].astype(str) + "|" + runs["track_cd"])
    runs["bucket"] = np.select([runs["umaban"] <= 4, runs["umaban"] <= 8, runs["umaban"] <= 12], [0, 1, 2], default=3)
    done = runs[runs["rel"].notna()].assign(_n=1.0, _rel=lambda f: f["rel"])
    bucket_total = asof_cumulative(done, runs, ["course", "bucket"], ["_rel", "_n"])
    course_total = asof_cumulative(done, runs, ["course"], ["_rel", "_n"])
    course_mean = shrink(course_total["_rel"].to_numpy(), course_total["_n"].to_numpy(), 0.5, K_COURSE)
    bucket_mean = shrink(bucket_total["_rel"].to_numpy(), bucket_total["_n"].to_numpy(), course_mean, K_COURSE)
    out["cw_flag"] = ((runs["venue"] == "07") & dirt & (runs["umaban"] >= 13)).astype(float)
    out["cw_umaban13"] = (runs["umaban"] >= 13).astype(float)
    out["cw_course_gap"] = np.where(course_total["_n"] > 0, bucket_mean - course_mean, np.nan)
    out["cw_course_n"] = bucket_total["_n"].to_numpy()

    # --- 持ちタイム ---
    fig = np.full(len(runs), np.nan)
    if figures is not None:
        lookup = figures.drop_duplicates(["race_id", "horse_id"]).set_index(["race_id", "horse_id"])["absolute_speed_figure"]
        fig = pd.to_numeric(pd.Series(lookup.reindex(pd.MultiIndex.from_frame(runs[["race_id", "horse_id"]])).to_numpy()), errors="coerce") \
            .clip(*FIG_CLIP).to_numpy(dtype=float)
    runs["fig"] = fig
    best = _best_figures(runs, fig)
    runs["dband"] = distance_band(runs["distance_m"])
    winners = runs[(runs["finish"] == 1) & np.isfinite(runs["fig"])].assign(_n=1.0, _f=lambda f: f["fig"], _f2=lambda f: f["fig"] ** 2)
    ref = asof_cumulative(winners, runs, ["class_label", "surface", "dband"], ["_n", "_f", "_f2"])
    with np.errstate(divide="ignore", invalid="ignore"):
        ref_mean = np.where(ref["_n"] >= 30, ref["_f"] / ref["_n"], np.nan)
        ref_sd = np.sqrt(np.maximum(np.where(ref["_n"] >= 30, ref["_f2"] / ref["_n"] - ref_mean ** 2, np.nan), 0.0))
    ref_sd = np.where(ref_sd > 0, ref_sd, np.nan)
    gap_best = best["best"].to_numpy() - ref_mean
    out["tm_n_cond"], out["tm_best_fig_cond"], out["tm_best3_fig_cond"] = best["n"], best["best"], best["best3"]
    out["tm_class_ref"] = ref_mean
    out["tm_gap"], out["tm_gap3"] = gap_best, best["best3"].to_numpy() - ref_mean
    out["tm_gap_z"] = gap_best / ref_sd
    out["tm_short_flag"] = np.where(np.isfinite(out["tm_gap_z"]), (out["tm_gap_z"] <= SHORT_Z).astype(float), np.nan)

    # --- 急昇格 ---
    level = runs["class_rank"]
    last_level = g["class_rank"].shift(1)
    max3 = pd.concat([g["class_rank"].shift(lag) for lag in (1, 2, 3)], axis=1).max(axis=1)
    win = (runs["finish"] == 1)
    not_win_group = (~win).groupby(horse, sort=False).cumsum()
    streak = win.astype(float).groupby([horse, not_win_group], sort=False).cumsum()
    streak_before = streak.groupby(horse, sort=False).shift(1).fillna(0.0)
    margins = margin_table(runs)
    own_margin = runs["race_id"].map(margins).where(win)
    last_margin = own_margin.groupby(horse, sort=False).shift(1)
    last_fig_gap = pd.Series(fig, index=runs.index).groupby(horse, sort=False).shift(1) - ref_mean
    graded, handicap = runs["graded"], runs["handicap"]
    strong = (last_margin >= STRONG_WIN_MARGIN_S) | (last_fig_gap >= 0)
    out["pm_level_today"], out["pm_level_last"], out["pm_level_max3"] = level, last_level, max3
    out["pm_jump"], out["pm_jump_max3"] = level - last_level, level - max3
    out["pm_graded"], out["pm_handicap"] = graded.astype(float), handicap.astype(float)
    out["pm_win_streak"] = streak_before
    out["pm_last_win_margin_s"], out["pm_last_fig_gap"] = last_margin, last_fig_gap
    out["pm_rush_flag"] = (graded & ~handicap & (streak_before >= 2) & (last_level <= 4) & ~strong).astype(float)

    # --- 去勢明け(出馬表の性別と前走までの体重) ---
    gelding = runs["sex"] == 3
    prior_gelding = prior_cumulative(gelding.astype(float), [horse])
    first_gelding = gelding & (prior_gelding == 0) & (n_prev > 0)
    weights = [g["weight"].shift(lag) for lag in range(1, 7)]
    out["gd_is"] = gelding.astype(float)
    out["gd_first"] = first_gelding.astype(float)
    out["gd_runs_since"] = np.where(gelding, prior_gelding, np.nan)
    out["gd_layoff_days"] = np.where(first_gelding, days_since, np.nan)
    out["bw_prev"] = weights[0]
    out["bw_prev_delta"] = g["weight_delta"].shift(1)
    out["bw_prev_vs_mean5"] = weights[0] - pd.concat(weights[1:], axis=1).mean(axis=1)
    last_known = runs["weight"].groupby(horse, sort=False).shift(1).groupby(horse, sort=False).ffill()
    delta_today = runs["weight"] - last_known
    out["bw_today"] = runs["weight"]
    out["bw_today_delta"] = delta_today
    out["bw_today_delta_pct"] = delta_today / last_known * 100.0
    out["gd_first_x_today_loss"] = first_gelding.astype(float) * np.maximum(0.0, -delta_today)
    out["gd_today_loss_flag"] = np.where(delta_today.notna(), (first_gelding & (delta_today <= -6)).astype(float), np.nan)

    # --- 骨折明け(代理: 故障理由のDBが無いため、競走中止・長期休養・急落から推定) ---
    hcode = pd.factorize(horse)[0].astype(np.int64)
    day = day_number(runs["date"])
    long_layoff_run = (np.nan_to_num(days_since, nan=0.0) >= LONG_LAYOFF_DAYS).astype(float)
    last_dnf = (g["ijo"].shift(1) == 4)
    collapse = g["rel"].shift(1) - pd.concat([g["rel"].shift(lag) for lag in (2, 3, 4)], axis=1).mean(axis=1)
    n_long = _window_count(long_layoff_run, hcode, day, 730)
    out["fx_layoff_days"] = days_since
    out["fx_long_layoff"] = np.where(np.isfinite(days_since), (days_since >= LONG_LAYOFF_DAYS).astype(float), np.nan)
    out["fx_last_dnf"] = np.where(n_prev > 0, last_dnf.astype(float), np.nan)
    out["fx_dnf_layoff_days"] = np.where(last_dnf, days_since, np.nan)
    out["fx_n_dnf_730"] = _window_count((runs["ijo"] == 4).to_numpy(), hcode, day, 730)
    out["fx_prev_collapse"] = collapse
    out["fx_n_long_layoff_730"] = n_long
    out["fx_proxy_flag"] = np.where(np.isfinite(days_since), ((days_since >= LONG_LAYOFF_DAYS) & (last_dnf | (collapse >= 0.4) | (n_long >= 2))).astype(float), np.nan)
    return out
