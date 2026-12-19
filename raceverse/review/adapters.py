"""回顧用データ読み込み。既存DBは読み取り専用(mode=ro)。既存アダプタの races/runs/laps に回顧用の列を足す。"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from raceverse.adapters.race_data import RACE_KEY, load_race_data, make_race_id
from raceverse.config import DEFAULT_DB
from raceverse.review.classes import add_class_columns

RA_EXTRA = RACE_KEY + [
    "headDataKubun", "headMakeDate", "HassoTime", "GradeCD", "JyokenInfoSyubetuCD", "TenkoBabaTenkoCD",
    "JyokenInfoJyokenCD0", "JyokenInfoJyokenCD1", "JyokenInfoJyokenCD2", "JyokenInfoJyokenCD3", "JyokenInfoJyokenCD4",
] + [f"CornerInfo{i}{k}" for i in range(4) for k in ("Corner", "Jyuni")]
SE_EXTRA = RACE_KEY + ["headDataKubun", "headMakeDate", "KettoNum", "IJyoCD"]


@dataclass
class ReviewData:
    races: pd.DataFrame
    runs: pd.DataFrame
    laps: np.ndarray  # [n_races, 25] 秒。先頭馬の区間タイム(全馬の個別ラップではない)
    corner_strings: pd.DataFrame  # race_id, corner(1-4), text
    warnings: List[str] = field(default_factory=list)


def _read_ro(db_path: Path, table: str, columns: List[str], min_year: int, upcoming_from: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """確定データ(headDataKubun=7)。upcoming_from があれば、その日以降は区分を問わず(出馬表を含め)読む。"""
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        where = f"(headDataKubun='7' AND idYear >= '{int(min_year)}')"
        if upcoming_from is not None:
            where += f" OR (idYear || idMonthDay >= '{pd.Timestamp(upcoming_from).strftime('%Y%m%d')}')"
        return pd.read_sql_query(f"SELECT {', '.join(columns)} FROM {table} WHERE {where}", connection)
    finally:
        connection.close()


def _latest_record(frame: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    """同じキーの行は確定(7)を優先し、なければ headMakeDate が新しいもの。"""
    ordered = frame.assign(_final=(frame["headDataKubun"].astype(str) == "7").astype(int)).sort_values(["_final", "headMakeDate"])
    return ordered.drop_duplicates(keys, keep="last").drop(columns="_final")


def _parse_hasso(values: pd.Series) -> pd.Series:
    text = values.fillna("").astype(str).str.strip().str.zfill(4)
    hours = pd.to_numeric(text.str[:2], errors="coerce")
    minutes = pd.to_numeric(text.str[2:], errors="coerce")
    minute_of_day = hours * 60 + minutes
    return minute_of_day.where((hours <= 23) & (minutes <= 59) & (text != "0000"))


def _corner_table(ra: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for i in range(4):
        corner = pd.to_numeric(ra[f"CornerInfo{i}Corner"], errors="coerce")
        text = ra[f"CornerInfo{i}Jyuni"].fillna("").astype(str).str.strip()
        keep = corner.between(1, 4) & (text != "")
        parts.append(pd.DataFrame({"race_id": ra.loc[keep, "race_id"], "corner": corner[keep].astype(int), "text": text[keep]}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["race_id", "corner", "text"])


def load_review_data(
    db_path: Path = DEFAULT_DB,
    min_year: int = 2015,
    upcoming_from: Optional[pd.Timestamp] = None,
    include_started_nonfinishers: bool = False,
) -> ReviewData:
    """upcoming_from を渡すと、その日以降の未確定の出走表(結果なし)も読む。結果のない走は時計指数がNaNになるだけで、
    事前特徴(過去走由来)は確定済みレースと同じコードで作られる。"""
    base = load_race_data(
        db_path=db_path,
        min_year=min_year,
        upcoming_from=upcoming_from,
        include_started_nonfinishers=include_started_nonfinishers,
    )
    ra = _read_ro(Path(db_path), "NL_RA_RACE", RA_EXTRA, min_year, upcoming_from)
    ra["race_id"] = make_race_id(ra)
    ra = _latest_record(ra, ["race_id"])
    ra["hasso_minute"] = _parse_hasso(ra["HassoTime"])
    keep = ["race_id", "hasso_minute", "GradeCD", "JyokenInfoSyubetuCD", "TenkoBabaTenkoCD"] + [
        f"JyokenInfoJyokenCD{i}" for i in range(5)]
    races = base.races.merge(ra[keep], on="race_id", how="left")
    races = add_class_columns(races)
    races["post_time"] = races["date"] + pd.to_timedelta(races["hasso_minute"], unit="m")
    races = races.rename(columns={"TenkoBabaTenkoCD": "weather_cd"})

    se = _read_ro(Path(db_path), "NL_SE_RACE_UMA", SE_EXTRA, min_year, upcoming_from)
    se["race_id"] = make_race_id(se)
    se["horse_id"] = se["KettoNum"].astype(str)
    se = _latest_record(se, ["race_id", "horse_id"])
    runs = base.runs.merge(se[["race_id", "horse_id", "IJyoCD"]], on=["race_id", "horse_id"], how="left")
    runs = runs.rename(columns={"IJyoCD": "abnormal_cd"})

    order = {rid: i for i, rid in enumerate(base.races["race_id"])}
    races = races.iloc[np.argsort([order[r] for r in races["race_id"]], kind="stable")].reset_index(drop=True)
    corners = _corner_table(ra[ra["race_id"].isin(set(races["race_id"]))])
    return ReviewData(races=races, runs=runs, laps=base.laps, corner_strings=corners, warnings=list(base.warnings))
