"""コーナー通過順位と馬群間隔記号(仕様4.1)。

コーナー順位は位置の順序であり、馬身差・区間時計・走行距離ロスを直接意味しない。馬群間隔記号は区間制約(順序尺度)として保持し、
馬身差へは換算しない: JRA-VAN記号の馬身対応はリポジトリ内で確認できていないため corner_gap_min/max_lengths は常にNULL。
  記号の順序尺度(単調に間隔が広がる前提のみ使う): 0=同一カッコ内(横並び) / 1=',' または記号なし(隣接) / 2='-' / 3='='
"""

from __future__ import annotations

import re
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from raceverse.review.lap_reference import course_key
from raceverse.review.stats import month_start, past_only_moments, shrink

TIGHT_LEVEL_MAX = 1
FRONT_PACK_N = 5
_TOKEN = re.compile(r"(\d+)|([(),\-=*])")


def parse_corner_string(text: str) -> List[Dict]:
    """'(*3,5)(1,7)4(8,10)-12' -> [{'umaban':3,'order':0,'gap_before':None,'group':0}, ...]

    gap_before は「1つ前方の馬(群)との間隔の順序尺度」。先頭は None。横並び(カッコ内の2頭目以降)は 0。
    """
    out: List[Dict] = []
    in_group = False
    first_in_group = False
    group_id = -1
    pending: Optional[int] = None
    for number, symbol in _TOKEN.findall(text or ""):
        if number:
            if in_group and not first_in_group:
                gap: Optional[int] = 0
            else:
                gap = None if not out else (1 if pending is None else pending)
                if not in_group:
                    group_id += 1
            first_in_group = False
            out.append({"umaban": int(number), "order": len(out), "gap_before": gap, "group": group_id})
            pending = None
        elif symbol == "(":
            in_group, first_in_group = True, True
            group_id += 1
        elif symbol == ")":
            in_group, first_in_group = False, False
            pending = None
        elif not in_group:
            if symbol == ",":
                pending = 1 if pending is None else pending
            elif symbol == "-":
                pending = 2
            elif symbol == "=":
                pending = 3
    return out


def front_pack_congestion(parsed: List[Dict], front_n: int = FRONT_PACK_N) -> Tuple[float, int]:
    """先頭 front_n 頭の隣接間隔のうち、順序尺度が TIGHT_LEVEL_MAX 以下の割合。(割合, 使えた間隔数)。"""
    gaps = [item["gap_before"] for item in parsed[:front_n][1:] if item["gap_before"] is not None]
    if not gaps:
        return float("nan"), 0
    return float(np.mean([g <= TIGHT_LEVEL_MAX for g in gaps])), len(gaps)


def build_race_congestion(corner_strings: pd.DataFrame) -> pd.DataFrame:
    """レースごとに、最初に使える角の先頭集団密集度。信頼度は取得できた間隔数と角の位置で表す。"""
    rows = []
    for race_id, group in corner_strings.sort_values(["race_id", "corner"]).groupby("race_id", sort=False):
        first = group.iloc[0]
        parsed = parse_corner_string(first["text"])
        value, n_gaps = front_pack_congestion(parsed)
        rows.append({"race_id": race_id, "front_pack_congestion": value, "front_pack_gap_n": n_gaps,
                     "front_pack_corner": int(first["corner"])})
    return pd.DataFrame(rows)


def _relative(rank: np.ndarray, size: np.ndarray) -> np.ndarray:
    valid = (rank >= 1) & (rank <= size) & (size > 1)
    return np.where(valid, (rank - 1) / np.maximum(size - 1, 1), np.nan)


def horse_positions(runs: pd.DataFrame, corner_strings: pd.DataFrame) -> pd.DataFrame:
    """relative_position = (rank-1)/(N-1)。0=先頭, 1=最後方。position_gain>0 は前進。"""
    size = runs["field_size"].to_numpy(dtype=float)
    rel = np.column_stack([_relative(runs[f"c{i}"].to_numpy(dtype=float), size) for i in (1, 2, 3, 4)])
    has = np.isfinite(rel)
    first_idx = np.where(has.any(axis=1), has.argmax(axis=1), 0)
    last_idx = np.where(has.any(axis=1), 3 - has[:, ::-1].argmax(axis=1), 0)
    rows = np.arange(len(runs))
    first = np.where(has.any(axis=1), rel[rows, first_idx], np.nan)
    last = np.where(has.any(axis=1), rel[rows, last_idx], np.nan)
    n_corners = has.sum(axis=1)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        variability = np.where(n_corners >= 2, np.nanstd(rel, axis=1), np.nan)
        front_share = np.where(n_corners >= 1, np.nansum(np.where(has, rel <= 0.25, False), axis=1) / np.maximum(n_corners, 1), np.nan)
    out = pd.DataFrame({
        "race_id": runs["race_id"].to_numpy(), "horse_id": runs["horse_id"].to_numpy(),
        "first_corner_relative_position": first, "last_corner_relative_position": last,
        "position_gain": np.where(n_corners >= 2, first - last, np.nan),
        "position_variability": variability, "front_quartile_corner_share": front_share,
        "corner_gap_min_lengths": np.nan, "corner_gap_max_lengths": np.nan,
        "position_corners_available": n_corners,
    })
    out["position_data_quality"] = np.where(n_corners == 0, "none", np.where(n_corners >= 3, "ok", "partial"))
    return _attach_last_corner_gap(out, runs, corner_strings)


def _attach_last_corner_gap(out: pd.DataFrame, runs: pd.DataFrame, corner_strings: pd.DataFrame) -> pd.DataFrame:
    """最終コーナーの1つ前方の馬との間隔記号(順序尺度)。記号が無ければNaN。"""
    last = corner_strings.sort_values(["race_id", "corner"]).groupby("race_id").tail(1)
    gap_lookup: Dict[Tuple[str, int], float] = {}
    for race_id, text in zip(last["race_id"], last["text"]):
        for item in parse_corner_string(text):
            gap_lookup[(race_id, item["umaban"])] = np.nan if item["gap_before"] is None else float(item["gap_before"])
    out["last_corner_gap_ahead_level"] = [gap_lookup.get((r, u), np.nan) for r, u in zip(runs["race_id"], runs["umaban"])]
    return out


def position_vs_gate_residual(runs: pd.DataFrame, races: pd.DataFrame, first_month: pd.Timestamp, alpha: float = 5.0) -> pd.Series:
    """初角相対位置 q の「枠・頭数・距離・馬場・騎手(過去平均)から予測した位置」との差。

    予測モデルは各月の月初より前のデータだけで学習(walk-forward)。騎手の過去平均も月初より前だけ。正 = 予測より後ろ。
    """
    frame = runs[["race_id", "date", "horse_id", "jockey_code", "umaban", "wakuban", "field_size", "q_early"]].copy()
    meta = races.set_index("race_id")
    frame["course"] = frame["race_id"].map(course_key(races).set_axis(races["race_id"]))
    frame["surface"] = frame["race_id"].map(meta["surface"])
    frame["going"] = frame["race_id"].map(meta["going"])
    frame["month"] = month_start(frame["date"])
    jockey = past_only_moments(frame[frame["jockey_code"] != ""].assign(_one=1), ["jockey_code"],
                               frame.loc[frame["jockey_code"] != "", "month"], "q_early")
    frame["jockey_q"] = np.nan
    frame.loc[jockey.index, "jockey_q"] = shrink(jockey["mean"].to_numpy(), jockey["n"].to_numpy(),
                                                  np.full(len(jockey), 0.5), 10.0)
    frame["jockey_q"] = frame["jockey_q"].fillna(0.5)
    n = frame["field_size"].to_numpy(dtype=float)
    numeric = np.column_stack([
        (frame["umaban"] - 1) / np.maximum(n - 1, 1), (frame["wakuban"] - 1) / 7.0, n / 18.0,
        frame["jockey_q"], (frame["surface"] == "turf").astype(float), frame["going"] / 4.0,
    ])
    course_dummies = pd.get_dummies(frame["course"], dtype=float)
    design = np.hstack([numeric, course_dummies.to_numpy()])
    y = frame["q_early"].to_numpy(dtype=float)
    valid = np.isfinite(y) & (frame["field_size"].to_numpy() > 1)
    months = frame["month"].to_numpy()
    residual = np.full(len(frame), np.nan)
    for month in sorted(pd.unique(months[months >= np.datetime64(first_month)])):
        rows = np.flatnonzero(months == month)
        train = np.flatnonzero(valid & (months < month))
        if len(train) < 5000:
            continue
        model = Ridge(alpha=alpha).fit(design[train], y[train])
        residual[rows] = y[rows] - model.predict(design[rows])
    return pd.Series(residual, index=runs.index, name="position_vs_gate_residual")
