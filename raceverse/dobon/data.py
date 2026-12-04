"""race.db から、特徴量の元になる出走表(確定済みの全走 + 予測対象の出馬表)と調教を読む。"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from raceverse.adapters.race_data import RACE_KEY, make_race_id, surface_from_track_code
from raceverse.config import DEFAULT_DB
from raceverse.review.classes import add_class_columns

HISTORY_START_YEAR = 2012
JRA_VENUES = [f"{i:02d}" for i in range(1, 11)]
CANCELLED = {1, 3}  # IJyoCD: 1=出走取消, 3=競走除外 は出走に数えない(4=競走中止は出走)


def _num(series: pd.Series, default: float = np.nan) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default)


def _parse_msst(values: pd.Series) -> pd.Series:
    raw = _num(values, 0).astype(int)
    return ((raw // 1000) * 60 + (raw % 1000) / 10.0).where(raw > 0)


def load_runs(db_path: Path = DEFAULT_DB, min_year: int = HISTORY_START_YEAR, upcoming_from: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """平地の全出走(確定済み)と、upcoming_from 以降の出馬表(結果なし)。1行=1頭の出走。

    確定済みの出走は取消・除外を除く(競走中止は残す。finish=0)。出馬表は確定済みのレースと重ならない未確定の行だけ。
    """
    ra_cols = RACE_KEY + ["headDataKubun", "headMakeDate", "Kyori", "TrackCD", "GradeCD", "JyokenInfoSyubetuCD", "JyokenInfoJyuryoCD",
                          "SyussoTosu"] + [f"JyokenInfoJyokenCD{i}" for i in range(5)]
    se_cols = RACE_KEY + ["headDataKubun", "headMakeDate", "Wakuban", "Umaban", "KettoNum", "SexCD", "Barei", "BaTaijyu", "ZogenFugo",
                          "ZogenSa", "IJyoCD", "KakuteiJyuni", "Time", "KyakusituKubun"]
    where = f"idYear >= '{int(min_year)}' AND idJyoCD BETWEEN '01' AND '10'"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        ra = pd.read_sql_query(f"SELECT {', '.join(ra_cols)} FROM NL_RA_RACE WHERE {where}", connection)
        se = pd.read_sql_query(f"SELECT {', '.join(se_cols)} FROM NL_SE_RACE_UMA WHERE {where}", connection)
    for frame in (ra, se):
        frame["race_id"] = make_race_id(frame)
        frame["date"] = pd.to_datetime(frame["idYear"].astype(str) + frame["idMonthDay"].astype(str), format="%Y%m%d", errors="coerce")
    confirmed_ra = ra[ra["headDataKubun"] == "7"].sort_values("headMakeDate").drop_duplicates("race_id", keep="last")
    confirmed_ids = set(confirmed_ra["race_id"])
    se["ijo"] = _num(se["IJyoCD"], 0).astype(int)
    confirmed_se = se[(se["headDataKubun"] == "7") & ~se["ijo"].isin(CANCELLED)]
    parts_ra, parts_se = [confirmed_ra], [confirmed_se.sort_values("headMakeDate").drop_duplicates(["race_id", "KettoNum"], keep="last")]
    if upcoming_from is not None:
        start = pd.Timestamp(upcoming_from)
        card_ra = ra[(ra["date"] >= start) & ~ra["race_id"].isin(confirmed_ids)].sort_values("headMakeDate").drop_duplicates("race_id", keep="last")
        card_se = se[(se["date"] >= start) & ~se["race_id"].isin(confirmed_ids) & (_num(se["KakuteiJyuni"], 0) == 0)
                     & (_num(se["Umaban"], 0) > 0) & ~se["ijo"].isin(CANCELLED)]
        parts_ra.append(card_ra)
        parts_se.append(card_se.sort_values("headMakeDate").drop_duplicates(["race_id", "KettoNum"], keep="last"))
    races = pd.concat(parts_ra, ignore_index=True)
    races["is_upcoming"] = ~races["race_id"].isin(confirmed_ids)
    races["surface"] = surface_from_track_code(races["TrackCD"])
    races = races[races["surface"].isin(["turf", "dirt"])].copy()
    races["distance_m"] = _num(races["Kyori"], 0).astype(int)
    races["track_cd"] = races["TrackCD"].astype(str).str.strip()
    races["handicap"] = races["JyokenInfoJyuryoCD"].astype(str).str.strip().eq("1")
    races = add_class_columns(races)
    runs = pd.concat(parts_se, ignore_index=True)
    runs = runs.merge(races[["race_id", "surface", "distance_m", "track_cd", "class_label", "class_rank", "is_graded", "handicap",
                             "is_upcoming", "SyussoTosu"]], on="race_id", how="inner", validate="many_to_one")
    out = pd.DataFrame({
        "race_id": runs["race_id"], "horse_id": runs["KettoNum"].astype(str), "date": runs["date"],
        "venue": runs["idJyoCD"].astype(str), "race_num": _num(runs["idRaceNum"], 0).astype(int),
        "umaban": _num(runs["Umaban"], 0).astype(int), "wakuban": _num(runs["Wakuban"], 0).astype(int),
        "sex": _num(runs["SexCD"], 0).astype(int), "age": _num(runs["Barei"], 0).astype(int),
        "weight": _num(runs["BaTaijyu"]).where(lambda s: (s >= 250) & (s <= 700)), "ijo": runs["ijo"],
        "finish": _num(runs["KakuteiJyuni"], 0).astype(int), "time_sec": _parse_msst(runs["Time"]),
        "style": _num(runs["KyakusituKubun"], 0).astype(int), "surface": runs["surface"], "distance_m": runs["distance_m"],
        "track_cd": runs["track_cd"], "class_label": runs["class_label"], "class_rank": runs["class_rank"],
        "graded": runs["is_graded"].astype(bool), "handicap": runs["handicap"].astype(bool), "is_upcoming": runs["is_upcoming"].astype(bool),
    })
    delta = _num(runs["ZogenSa"]).where(lambda s: s < 999)
    sign = np.where(runs["ZogenFugo"].astype(str).str.strip() == "-", -1.0, 1.0)
    out["weight_delta"] = (delta * sign).where(out["weight"].notna())
    starters = out.groupby("race_id")["horse_id"].transform("size")
    declared = _num(runs["SyussoTosu"], 0)
    out["field_size"] = np.where(out["is_upcoming"], np.where(declared > 0, declared, starters), starters).astype(int)
    out = out[out["date"].notna() & (out["umaban"] > 0)]
    return out.sort_values(["horse_id", "date", "race_id"], kind="stable").reset_index(drop=True)


def load_workouts(db_path: Path = DEFAULT_DB, min_date: str = "20110601") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(坂路, ウッド)。タイムは秒。t4=4F合計、t1=最後の1F(200m)、l2=最後から2つ目の1F。0(未計測)はNaN。"""
    def read(table: str, extra: str) -> pd.DataFrame:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
            return pd.read_sql_query(
                f"SELECT TresenKubun, ChokyoDate, KettoNum, HaronTime4, LapTime2, LapTime1{extra} FROM {table} WHERE ChokyoDate >= '{min_date}'", connection)

    def tidy(frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame({"horse_id": frame["KettoNum"].astype(str), "center": frame["TresenKubun"].astype(str).str.strip()})
        out["date"] = pd.to_datetime(frame["ChokyoDate"].astype(str), format="%Y%m%d", errors="coerce")
        for name, column, scale in (("t4", "HaronTime4", 10.0), ("l2", "LapTime2", 10.0), ("t1", "LapTime1", 10.0)):
            values = _num(frame[column])
            out[name] = (values / scale).where(values > 0)
        return out[out["date"].notna()]

    slope = tidy(read("NL_HC_HANRO", ""))
    slope["group"] = "h" + slope["center"]
    wood_raw = read("NL_WC_WOOD", ", Course, BabaAround")
    wood = tidy(wood_raw)
    wood["group"] = "w" + wood["center"] + wood_raw.loc[wood.index, "Course"].astype(str).str.strip() + wood_raw.loc[wood.index, "BabaAround"].astype(str).str.strip()
    return slope.reset_index(drop=True), wood.reset_index(drop=True)
