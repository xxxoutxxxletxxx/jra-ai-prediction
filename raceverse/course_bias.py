"""コース別の脚質・枠順バイアス(as-of統計)と走破性能モデル用の特徴量。

統計は「予測対象レースより前の日付」の確定結果だけから作る(同日のレースは使わない)。
各出走の期待値は勝利=1/頭数・複勝(3着以内)=3/頭数で、比率 r = 実績 / 期待 を階層的にベイズ縮約する:
    r_L = (実績_L + K_L * r_親) / (期待_L + K_L)
上位集計(馬場種別) -> 詳細コース全体 -> 競馬場x馬場種別x開催週 -> 使用コースx開催週x馬場状態 -> 同開催・同コースのこれまで、の順に
サンプルが少ない条件ほど親の値へ縮む。特徴量は対数比率で、勝敗確率には直接掛けず走破性能モデルの説明変数に使う。

過去走の脚質は「その過去レースの序盤位置(結果)」から付けるが、予測対象レース自身の結果は一切使わない。
予測側の脚質はシミュレーションで抽選した序盤位置から決める(逃げ=先頭1頭)。
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from raceverse.config import CourseBiasConfig
from raceverse.schemas import RaceBias

LOGGER = logging.getLogger(__name__)
N_STYLE, N_DRAW, N_DG, N_PACE = 4, 8, 3, 3
N_DISTANCE_CHANGE = 3
STYLE_NAMES = ["lead", "front", "stalk", "closer"]
VALS = ["n", "e_win", "w", "e_place", "p"]
NUMBER_RANK_GRID = np.linspace(0.0, 1.0, 9)

S0 = ["surface"]
S1 = ["track", "surface", "distance_m", "track_cd"]
S2 = S1 + ["course_kubun"]
S_TRACK_STAGE = ["track", "surface", "stage"]
S3 = S2 + ["stage", "ggrp"]
S4 = S2 + ["meet_id"]
D0 = ["surface", "fb"]
D1 = S1 + ["fb"]
D2 = D1 + ["course_kubun"]
D_TRACK_STAGE = ["track", "surface", "stage", "fb"]
D3 = D2 + ["stage", "ggrp"]
D4 = D2 + ["meet_id"]
DC0 = S0
DC1 = ["track", "surface"]
DC2 = S2


def draw_group(wakuban: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(wakuban), 1, 8)
    return np.where(w <= 3, 0, np.where(w <= 6, 1, 2))


def meet_stage(day: np.ndarray) -> np.ndarray:
    """0=開催1週目、1=2週目、2=3週目以降(開催日2日を1週とする)。"""
    return np.where(day <= 2, 0, np.where(day <= 4, 1, 2))


def going_group(going: np.ndarray) -> np.ndarray:
    """0=未発表, 1=良, 2=稍重以上。"""
    return np.where(going <= 0, 0, np.where(going == 1, 1, 2))


def style_from_q(q: np.ndarray, is_lead: np.ndarray, front_q: float, stalk_q: float) -> np.ndarray:
    sid = np.where(q <= front_q, 1, np.where(q <= stalk_q, 2, 3))
    return np.where(is_lead, 0, sid)


def style_ids(q_adj: np.ndarray, front_q: float, stalk_q: float) -> np.ndarray:
    """シミュレーションの序盤位置[S,N]から脚質ID(0逃げ/1先行/2差し/3追込)。先頭の1頭だけが逃げ。"""
    lead = np.zeros(q_adj.shape, dtype=bool)
    np.put_along_axis(lead, q_adj.argmin(axis=1)[:, None], True, axis=1)
    return style_from_q(q_adj, lead, front_q, stalk_q)


def pace_bucket(pace: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    return np.digitize(pace, np.asarray(edges, dtype=float))  # 0=速い, 1=ミドル, 2=遅い


def _log(x: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(x, 1e-6))


class CourseBiasEngine:
    def __init__(self, races: pd.DataFrame, runs: pd.DataFrame, cfg: CourseBiasConfig):
        positive = (
            cfg.number_rank_half_life_days,
            cfg.number_rank_season_bandwidth_months,
            cfg.number_rank_position_bandwidth,
        )
        nonnegative = (
            cfg.number_rank_track_shrinkage,
            cfg.number_rank_course_shrinkage,
            cfg.number_rank_significance_z,
        )
        if not all(np.isfinite(value) and value > 0 for value in positive):
            raise ValueError("number-rank half-life and smoothing bandwidths must be finite and positive")
        if not all(np.isfinite(value) and value >= 0 for value in nonnegative):
            raise ValueError("number-rank shrinkage and significance settings must be finite and nonnegative")
        self.cfg = cfg
        self.races = races
        self.H = self._history(races, runs)
        if cfg.number_rank_enabled:
            self._number_track_history, self._number_course_history = self._number_position_history()
        else:
            self._number_track_history, self._number_course_history = {}, {}
        self._number_profile_cache: Dict[object, np.ndarray] = {}
        self._cache: Dict[object, RaceBias] = {}

    def _derived(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame["stage"] = meet_stage(frame["meet_day"].to_numpy())
        frame["ggrp"] = going_group(frame["going"].to_numpy())
        frame["fb"] = (frame["field_size"].to_numpy() >= self.cfg.large_field).astype(int)
        return frame

    def _history(self, races: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        cols = ["race_id", "date", "surface", "track", "distance_m", "track_cd", "course_kubun", "meet_id", "meet_day",
                "going", "pace_delta", "field_size"]
        confirmed = races.loc[~races["is_upcoming"], cols]
        run_cols = ["race_id", "horse_id", "wakuban", "finish", "q_early", "early_rank", "umaban", "popularity"]
        r = runs.loc[runs["finish"] > 0, [c for c in run_cols if c in runs]].copy()
        for column in ("umaban", "popularity"):
            if column not in r:
                r[column] = np.nan
        h = r.merge(confirmed, on="race_id", how="inner")
        h["distance_change_group"] = -1
        if "horse_id" in h:
            h = h.sort_values(["horse_id", "date", "race_id"], kind="stable")
            prior_distance = h.groupby("horse_id", sort=False)["distance_m"].shift()
            prior_surface = h.groupby("horse_id", sort=False)["surface"].shift()
            same_surface = prior_surface.eq(h["surface"])
            h.loc[same_surface & prior_distance.eq(h["distance_m"]), "distance_change_group"] = 0
            h.loc[same_surface & prior_distance.gt(h["distance_m"]), "distance_change_group"] = 1
            h.loc[same_surface & prior_distance.lt(h["distance_m"]), "distance_change_group"] = 2
        h = h[h["field_size"] >= cfg.min_field].copy()
        h = self._derived(h)
        fs = h["field_size"].to_numpy(dtype=float)
        h["n"] = 1.0
        h["e_win"] = 1.0 / fs
        h["e_place"] = np.minimum(3.0, fs) / fs
        h["w"] = (h["finish"] == 1).astype(float)
        h["p"] = (h["finish"] <= 3).astype(float)
        umaban = h["umaban"].to_numpy(dtype=float)
        popularity = h["popularity"].to_numpy(dtype=float)
        finish = h["finish"].to_numpy(dtype=float)
        valid_rank = (
            np.isfinite(umaban) & (umaban >= 1) & (umaban <= fs)
            & np.isfinite(popularity) & (popularity >= 1) & (popularity <= fs)
            & (finish <= fs) & (fs > 1)
        )
        h["number_position"] = np.where(valid_rank, (umaban - 1) / np.maximum(fs - 1, 1), np.nan)
        h["rank_advantage"] = np.where(valid_rank, (popularity - finish) / np.maximum(fs - 1, 1), np.nan)
        q = h["q_early"].to_numpy(dtype=float)
        style = style_from_q(np.nan_to_num(q, nan=1.0), h["early_rank"].to_numpy() == 1, cfg.front_q, cfg.stalk_q)
        h["style"] = np.where(np.isfinite(q), style, -1)
        wk = h["wakuban"].to_numpy()
        h["wakuban_c"] = np.where((wk >= 1) & (wk <= 8), wk, -1)
        dg = np.where(h["wakuban_c"] > 0, draw_group(wk), -1)
        h["dg"] = dg
        h["sd"] = np.where((h["style"] >= 0) & (dg >= 0), h["style"] * N_DG + dg, -1)
        bucket = np.where(np.isfinite(h["pace_delta"]), pace_bucket(h["pace_delta"].fillna(0.0).to_numpy(), cfg.pace_edges_sec), -1)
        h["ps"] = np.where((bucket >= 0) & (h["style"] >= 0), bucket * N_STYLE + h["style"], -1)
        h["pd"] = np.where((bucket >= 0) & (dg >= 0), bucket * N_DG + dg, -1)
        return h

    def _number_position_history(self):
        h = self.H.dropna(subset=["number_position", "rank_advantage"]).copy()
        course_keys = ["track", "surface", "distance_m", "track_cd", "course_kubun"]
        track_keys = ["track", "surface"]

        def pack(group):
            group = group.sort_values("date", kind="stable")
            return (
                group["date"].to_numpy(dtype="datetime64[D]").astype(np.int64),
                group["date"].dt.month.to_numpy(dtype=np.int8),
                group["number_position"].to_numpy(dtype=float),
                group["rank_advantage"].to_numpy(dtype=float),
            )

        track_history = {
            key if isinstance(key, tuple) else (key,): pack(group)
            for key, group in h.groupby(track_keys, sort=False, dropna=False)
        }
        course_history = {
            key if isinstance(key, tuple) else (key,): pack(group)
            for key, group in h.groupby(course_keys, sort=False, dropna=False)
        }
        return track_history, course_history

    def _position_statistics(self, history, target_date: pd.Timestamp):
        empty_mean = np.zeros(len(NUMBER_RANK_GRID), dtype=float)
        empty_se = np.full(len(NUMBER_RANK_GRID), np.inf, dtype=float)
        empty_n = np.zeros(len(NUMBER_RANK_GRID), dtype=float)
        if history is None:
            return empty_mean, empty_se, empty_n

        date_days, months, positions, scores = history
        target_day = np.datetime64(pd.Timestamp(target_date).date(), "D").astype(np.int64)
        stop = np.searchsorted(date_days, target_day, side="left")
        if stop == 0:
            return empty_mean, empty_se, empty_n

        date_days = date_days[:stop]
        months = months[:stop]
        positions = positions[:stop]
        scores = scores[:stop]
        age_days = target_day - date_days
        time_weight = np.exp2(-age_days / self.cfg.number_rank_half_life_days)
        month_delta = np.abs(months.astype(int) - pd.Timestamp(target_date).month)
        month_delta = np.minimum(month_delta, 12 - month_delta)
        season_weight = np.exp(
            -0.5 * (month_delta / self.cfg.number_rank_season_bandwidth_months) ** 2
        )
        base_weight = time_weight * season_weight
        position_weight = np.exp(
            -0.5 * ((positions[:, None] - NUMBER_RANK_GRID[None, :])
                    / self.cfg.number_rank_position_bandwidth) ** 2
        )
        weights = base_weight[:, None] * position_weight
        sum_weight = weights.sum(axis=0)
        sum_weight_sq = np.square(weights).sum(axis=0)
        mean = np.divide(
            (weights * scores[:, None]).sum(axis=0),
            sum_weight,
            out=empty_mean.copy(),
            where=sum_weight > 0,
        )
        variance = np.maximum(
            np.divide(
                (weights * np.square(scores[:, None])).sum(axis=0),
                sum_weight,
                out=np.zeros_like(sum_weight),
                where=sum_weight > 0,
            ) - np.square(mean),
            0.0,
        )
        effective_n = np.divide(
            np.square(sum_weight),
            sum_weight_sq,
            out=empty_n.copy(),
            where=sum_weight_sq > 0,
        )
        standard_error = np.sqrt(np.divide(
            variance, effective_n, out=np.full_like(variance, np.inf), where=effective_n > 0
        ))
        return mean, standard_error, effective_n

    def _number_rank_profile(self, race: pd.Series) -> Optional[np.ndarray]:
        if not self.cfg.number_rank_enabled:
            return None
        course_key = tuple(race[c] for c in ("track", "surface", "distance_m", "track_cd", "course_kubun"))
        track_key = (race["track"], race["surface"])
        target_date = pd.Timestamp(race["date"])
        cache_key = (target_date, course_key)
        if cache_key in self._number_profile_cache:
            return self._number_profile_cache[cache_key]

        track_mean, track_se, track_n = self._position_statistics(
            self._number_track_history.get(track_key), target_date
        )
        track_weight = track_n / (track_n + self.cfg.number_rank_track_shrinkage)
        parent = track_mean * track_weight
        parent_se = np.zeros_like(track_se)
        np.multiply(track_se, track_weight, out=parent_se, where=track_n > 0)

        course_mean, course_se, course_n = self._position_statistics(
            self._number_course_history.get(course_key), target_date
        )
        course_weight = course_n / (course_n + self.cfg.number_rank_course_shrinkage)
        profile = parent + course_weight * (course_mean - parent)
        course_se = np.where(course_n > 0, course_se, 0.0)
        standard_error = np.sqrt(
            np.square((1.0 - course_weight) * parent_se)
            + np.square(course_weight * course_se)
        )
        supported = np.abs(profile) >= self.cfg.number_rank_significance_z * standard_error
        profile = np.where(supported & np.isfinite(profile), profile, 0.0)
        self._number_profile_cache[cache_key] = profile
        return profile

    @staticmethod
    def _codes(a: pd.DataFrame, b: pd.DataFrame, cols: List[str]):
        code_a = np.zeros(len(a), dtype=np.int64)
        code_b = np.zeros(len(b), dtype=np.int64)
        for c in cols:
            both = pd.concat([a[c], b[c]], ignore_index=True)
            codes, uniques = pd.factorize(both)
            card = max(len(uniques), 1)
            code_a = code_a * card + codes[:len(a)]
            code_b = code_b * card + codes[len(a):]
        return code_a, code_b

    def _asof(self, query: pd.DataFrame, cols: List[str], cat: str) -> pd.DataFrame:
        """query の各行について、同じ(条件, カテゴリ)の「日付が厳密に前」の累積実績・期待を返す。"""
        key = cols + [cat]
        h = self.H[self.H[cat] >= 0]
        agg = h.groupby(key + ["date"], sort=True)[VALS].sum().reset_index()
        agg[VALS] = agg.groupby(key)[VALS].cumsum()
        code_g, code_q = self._codes(agg, query, key)
        right = agg[["date"] + VALS].assign(k=code_g).sort_values("date", kind="stable")
        left = pd.DataFrame({"date": query["date"].to_numpy(), "k": code_q, "_row": np.arange(len(query))})
        merged = pd.merge_asof(left.sort_values("date", kind="stable"), right, on="date", by="k", allow_exact_matches=False)
        return merged.sort_values("_row")[VALS].fillna(0.0).reset_index(drop=True)

    def _chain(self, query: pd.DataFrame, levels: List[List[str]], cat: str, ks: List[float],
               prior_win: Optional[np.ndarray] = None, prior_place: Optional[np.ndarray] = None):
        rw = np.ones(len(query)) if prior_win is None else prior_win
        rp = np.ones(len(query)) if prior_place is None else prior_place
        mult = self.cfg.place_k_multiplier
        out = []
        for cols, k in zip(levels, ks):
            s = self._asof(query, cols, cat)
            rw = (s["w"].to_numpy() + k * rw) / (s["e_win"].to_numpy() + k)
            rp = (s["p"].to_numpy() + k * mult * rp) / (s["e_place"].to_numpy() + k * mult)
            out.append({"rw": rw, "rp": rp, "n": s["n"].to_numpy()})
        return out

    def _cross(self, races: pd.DataFrame, cat: str, count: int) -> pd.DataFrame:
        q = races.loc[races.index.repeat(count)].copy()
        q[cat] = np.tile(np.arange(count), len(races))
        return q.reset_index(drop=True)

    def compute(self, positions: Sequence[int], going_override: Optional[int] = None) -> None:
        todo = [int(p) for p in positions
                if ((int(p), int(going_override)) if going_override is not None else int(p)) not in self._cache]
        if not todo:
            return
        cols = ["race_id", "date", "surface", "track", "distance_m", "track_cd", "course_kubun", "meet_id", "meet_day",
                "going", "field_size"]
        races = self._derived(self.races.loc[todo, cols].copy())
        if going_override is not None:
            races["going"] = int(going_override)
            races = self._derived(races)
        races["field_size"] = races["field_size"].clip(lower=self.cfg.min_field)
        R, cfg = len(races), self.cfg

        def chain(levels, cat, count, ks, prior=None):
            q = self._cross(races, cat, count)
            res = self._chain(q, levels, cat, ks, None if prior is None else prior[0], None if prior is None else prior[1])
            return [{k: v.reshape(R, count) for k, v in r.items()} for r in res]

        style = chain([S0, S1, S2], "style", N_STYLE, cfg.k_win[:3])
        style += chain(
            [S_TRACK_STAGE, S3, S4], "style", N_STYLE,
            [cfg.k_track_stage, *cfg.k_win[3:]],
            (style[2]["rw"].reshape(-1), style[2]["rp"].reshape(-1)),
        )
        draw = chain([D0, D1, D2], "wakuban_c", N_DRAW + 1, cfg.k_win[:3])
        draw += chain(
            [D_TRACK_STAGE, D3, D4], "wakuban_c", N_DRAW + 1,
            [cfg.k_track_stage, *cfg.k_win[3:]],
            (draw[2]["rw"].reshape(-1), draw[2]["rp"].reshape(-1)),
        )  # 先頭列(0)は未使用: 枠番1-8は列1-8
        draw = [{k: v[:, 1:] for k, v in r.items()} for r in draw]
        dgs = chain([D0, D1, D2], "dg", N_DG, cfg.k_dg)
        distance_change = chain([DC0, DC1, DC2], "distance_change_group", N_DISTANCE_CHANGE, cfg.k_win[:3])

        s2w, s2p = style[2]["rw"], style[2]["rp"]
        s0w, s0p = style[0]["rw"], style[0]["rp"]
        g2w, g2p = dgs[2]["rw"], dgs[2]["rp"]
        g0w, g0p = dgs[0]["rw"], dgs[0]["rp"]

        # 脚質 x 枠グループ(同コース): 周辺効果の積を事前に、積からの差分を交互作用とする
        pred_w = (s2w[:, :, None] * g2w[:, None, :]).reshape(R, N_STYLE * N_DG)
        pred_p = (s2p[:, :, None] * g2p[:, None, :]).reshape(R, N_STYLE * N_DG)
        joint = chain([D2], "sd", N_STYLE * N_DG, [cfg.k_joint], (pred_w.reshape(-1), pred_p.reshape(-1)))[0]
        inter = 0.5 * ((_log(joint["rw"]) - _log(pred_w)) + (_log(joint["rp"]) - _log(pred_p))).reshape(R, N_STYLE, N_DG)

        # ペース x 脚質: 全国のペース変調を事前に載せ、同コース脚質バイアスからの差分を特徴量にする
        ps0 = chain([S0], "ps", N_PACE * N_STYLE, [cfg.k_pace_root],
                    (np.repeat(s0w, N_PACE, axis=0).reshape(R, N_PACE, N_STYLE).reshape(-1),
                     np.repeat(s0p, N_PACE, axis=0).reshape(R, N_PACE, N_STYLE).reshape(-1)))[0]
        mod_w = (ps0["rw"].reshape(R, N_PACE, N_STYLE) / s0w[:, None, :])
        mod_p = (ps0["rp"].reshape(R, N_PACE, N_STYLE) / s0p[:, None, :])
        prior_w = (s2w[:, None, :] * mod_w).reshape(-1)
        prior_p = (s2p[:, None, :] * mod_p).reshape(-1)
        ps1 = chain([S2], "ps", N_PACE * N_STYLE, [cfg.k_pace_course], (prior_w, prior_p))[0]
        pstyle_w = (_log(ps1["rw"].reshape(R, N_PACE, N_STYLE)) - _log(s2w)[:, None, :])
        pstyle_p = (_log(ps1["rp"].reshape(R, N_PACE, N_STYLE)) - _log(s2p)[:, None, :])

        # ペース x 枠グループ
        pd0 = chain([D0], "pd", N_PACE * N_DG, [cfg.k_pace_root],
                    (np.tile(g0w[:, None, :], (1, N_PACE, 1)).reshape(-1), np.tile(g0p[:, None, :], (1, N_PACE, 1)).reshape(-1)))[0]
        dmod_w = pd0["rw"].reshape(R, N_PACE, N_DG) / g0w[:, None, :]
        dmod_p = pd0["rp"].reshape(R, N_PACE, N_DG) / g0p[:, None, :]
        pd1 = chain([D2], "pd", N_PACE * N_DG, [cfg.k_pace_course],
                    ((g2w[:, None, :] * dmod_w).reshape(-1), (g2p[:, None, :] * dmod_p).reshape(-1)))[0]
        pdraw = 0.5 * ((_log(pd1["rw"].reshape(R, N_PACE, N_DG)) - _log(g2w)[:, None, :])
                       + (_log(pd1["rp"].reshape(R, N_PACE, N_DG)) - _log(g2p)[:, None, :]))

        edges = np.asarray(cfg.pace_edges_sec, dtype=float)
        for i, pos in enumerate(races.index):
            key = (int(pos), int(going_override)) if going_override is not None else int(pos)
            self._cache[key] = RaceBias(
                style_win=_log(style[5]["rw"][i]), style_place=_log(style[5]["rp"][i]),
                style_n=style[2]["n"][i], style_n_meet=style[5]["n"][i],
                draw_win=_log(draw[5]["rw"][i]), draw_place=_log(draw[5]["rp"][i]),
                draw_n=draw[2]["n"][i], draw_n_meet=draw[5]["n"][i],
                inter=inter[i], pstyle_win=pstyle_w[i], pstyle_place=pstyle_p[i], pdraw=pdraw[i],
                distance_change_win=_log(distance_change[2]["rw"][i]),
                distance_change_place=_log(distance_change[2]["rp"][i]),
                number_rank_profile=(
                    self._number_rank_profile(races.loc[pos]) if cfg.number_rank_enabled else None
                ),
                front_q=cfg.front_q, stalk_q=cfg.stalk_q, pace_edges=edges,
            )

    def get(self, pos: int, going_override: Optional[int] = None) -> RaceBias:
        key = (int(pos), int(going_override)) if going_override is not None else int(pos)
        if key not in self._cache:
            self.compute([pos], going_override)
        return self._cache[key]


def number_rank_advantage(bias: RaceBias, umaban: np.ndarray, field_size: Optional[int]) -> np.ndarray:
    numbers = np.asarray(umaban, dtype=float)
    if field_size is None or field_size <= 1 or bias.number_rank_profile is None:
        return np.zeros(len(numbers), dtype=float)
    valid = np.isfinite(numbers) & (numbers >= 1) & (numbers <= field_size)
    relative_number = np.where(valid, (numbers - 1) / (field_size - 1), 0.5)
    values = np.interp(np.clip(relative_number, 0.0, 1.0), NUMBER_RANK_GRID, bias.number_rank_profile)
    return np.where(valid, values, 0.0)


def bias_feature_block(bias: RaceBias, wakuban: np.ndarray, q_adj: np.ndarray, pace: np.ndarray,
                       umaban: Optional[np.ndarray] = None, field_size: Optional[int] = None,
                       distance_change_group: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """[S,N]のバイアス特徴量(中心化前)。脚質・ペース区分はシミュレーションの値から決める。"""
    sid = style_ids(q_adj, bias.front_q, bias.stalk_q)
    wk = np.clip(np.asarray(wakuban, dtype=int), 1, 8)
    dg = draw_group(wk)
    pb = pace_bucket(pace, bias.pace_edges)[:, None]
    s, n = q_adj.shape
    draw_win = np.broadcast_to(bias.draw_win[wk - 1][None, :], (s, n))
    draw_place = np.broadcast_to(bias.draw_place[wk - 1][None, :], (s, n))
    number_rank_bias = (
        np.zeros(n, dtype=float) if umaban is None
        else number_rank_advantage(bias, umaban, field_size)
    )
    distance_win = np.zeros(n, dtype=float)
    distance_place = np.zeros(n, dtype=float)
    if distance_change_group is not None:
        groups = np.asarray(distance_change_group, dtype=int)
        valid = (groups >= 0) & (groups < N_DISTANCE_CHANGE)
        if bias.distance_change_win is not None:
            distance_win[valid] = bias.distance_change_win[groups[valid]]
        if bias.distance_change_place is not None:
            distance_place[valid] = bias.distance_change_place[groups[valid]]
    return {
        "style_win_bias_c": bias.style_win[sid],
        "style_place_bias_c": bias.style_place[sid],
        "draw_win_bias_c": draw_win,
        "draw_place_bias_c": draw_place,
        "number_rank_advantage_c": np.broadcast_to(number_rank_bias[None, :], (s, n)),
        "style_draw_interaction_c": bias.inter[sid, dg[None, :]],
        "pace_style_win_bias_c": bias.pstyle_win[pb, sid],
        "pace_style_place_bias_c": bias.pstyle_place[pb, sid],
        "pace_draw_interaction_c": bias.pdraw[pb, dg[None, :]],
        "course_distance_change_win_bias_c": np.broadcast_to(distance_win[None, :], (s, n)),
        "course_distance_change_place_bias_c": np.broadcast_to(distance_place[None, :], (s, n)),
    }
