"""馬の能力データベース(`review_horse_ability_db`)。馬1頭=1行の、as_of 時点の能力プロファイル。

回顧基盤の出力(補正時計指数・位置・上がり・適性)を「馬ごとに参照できる形」へまとめたもので、予想側の特徴(`features.py`)とは別に、
人が検索・並べ替え・説明に使う。すべて as_of 日より前の走だけから作る(同日・以降の走は使わない)。as_of を変えれば過去の時点も再現できる。

主な列(符号は 正 = 速い/強い。単位は秒相当の時計指数):
  base_ability_seconds / base_ability_w55_seconds : 基礎能力(縮小推定)。w55 は標準斤量55kgへ補正した指数から作ったもの(主に使う方)
  base_uncertainty_seconds / profile_confidence   : 不確実性 / n_eff/(n_eff+k)(走数が少ないほど低い)
  ability_percentile                              : 現役馬(as_of前365日以内に出走・3走以上)の w55 能力の分布の中での位置(0-100)
  recent_form_delta                               : 直近3走の斤量補正指数の平均 − 基礎能力(正 = 近走が基礎能力より良い)
  best_distance_band / best_going_group           : 履歴のある区分のうち適性値が最大のもの(履歴がなければNULL)
  recent_runs_json                                : 直近5走(race_id, 日付, 着順, クラス, 芝ダ, 距離, 斤量補正指数)
適性5軸・距離/馬場適性は `aptitude.py` の定義。説明力は小さい(`docs/review_model_validation.md`)ので、順位づけの主役は基礎能力。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from raceverse.review.aptitude import AXES, aptitude_snapshot
from raceverse.review.profile_model import ProfileParams, snapshot_at
from raceverse.review.store import DEFAULT_REVIEW_DB

ACTIVE_DAYS = 365
MIN_RUNS_FOR_REFERENCE = 3
RECENT_N = 5
SEX_JA = {"1": "牡", "2": "牝", "3": "セン"}
FIG_CLIP = (-8.0, 6.0)


def _best_key(text: Optional[str]) -> Optional[str]:
    if not isinstance(text, str):
        return None
    parsed = json.loads(text)
    return max(parsed, key=lambda key: parsed[key]["aptitude"]) if parsed else None


def build_horse_ability_db(runs: pd.DataFrame, horse_features: pd.DataFrame, races: pd.DataFrame, aptitude_inputs: pd.DataFrame,
                           as_of: pd.Timestamp, model_version: str, params: Optional[ProfileParams] = None) -> pd.DataFrame:
    """runs: race_id, horse_id, horse_name, date, age, sex, finish / horse_features: race_id, horse_id, absolute_speed_figure,
    absolute_speed_figure_w55, position_vs_gate_residual, late_speed_vs_field_s / races: race_id, class_label, surface, distance_m"""
    as_of = pd.Timestamp(as_of)
    frame = runs[["race_id", "horse_id", "horse_name", "date", "age", "sex", "finish"]].merge(
        horse_features[["race_id", "horse_id", "absolute_speed_figure", "absolute_speed_figure_w55", "position_vs_gate_residual",
                        "late_speed_vs_field_s"]], on=["race_id", "horse_id"], how="left").merge(
        races[["race_id", "class_label", "surface", "distance_m"]], on="race_id", how="left")
    history = frame[frame["date"] < as_of].sort_values(["horse_id", "date", "race_id"])
    base = snapshot_at(frame, as_of, model_version, params).set_index("horse_id")
    base_w55 = snapshot_at(frame.assign(absolute_speed_figure=frame["absolute_speed_figure_w55"]), as_of, model_version, params).set_index("horse_id")
    apt = aptitude_snapshot(aptitude_inputs, as_of).set_index("horse_id")

    grouped = history.groupby("horse_id", sort=False)
    last = grouped.tail(1).set_index("horse_id")
    out = pd.DataFrame({
        "horse_name": last["horse_name"], "sex": last["sex"].map(SEX_JA), "latest_age": last["age"],
        "n_runs": grouped.size(), "first_race_date": grouped["date"].min(), "last_race_date": last["date"], "last_race_id": last["race_id"],
    })
    fig = history["absolute_speed_figure_w55"].clip(*FIG_CLIP)
    history = history.assign(fig=fig)
    recent = history.groupby("horse_id", sort=False).tail(RECENT_N)
    out["best_figure_w55"] = history.groupby("horse_id", sort=False)["fig"].max()
    out["last_figure_w55"] = last["absolute_speed_figure_w55"].clip(*FIG_CLIP)
    out["mean3_figure_w55"] = history.groupby("horse_id", sort=False).tail(3).groupby("horse_id", sort=False)["fig"].mean()
    out["recent_runs_json"] = recent.groupby("horse_id", sort=False).apply(lambda g: json.dumps([
        {"race_id": r.race_id, "date": r.date.strftime("%Y-%m-%d"), "finish": None if pd.isna(r.finish) else int(r.finish),
         "class": r.class_label, "surface": r.surface, "distance_m": None if pd.isna(r.distance_m) else int(r.distance_m),
         "figure_w55": None if pd.isna(r.fig) else round(float(r.fig), 2)} for r in g.itertuples()], ensure_ascii=False), include_groups=False)
    cutoff = as_of - pd.Timedelta(days=ACTIVE_DAYS)
    out["n_runs_365d"] = history[history["date"] >= cutoff].groupby("horse_id").size().reindex(out.index).fillna(0).astype(int)
    out["is_active"] = (out["last_race_date"] >= cutoff).astype(int)

    out["base_ability_seconds"] = base["base_ability_seconds"]
    out["base_ability_w55_seconds"] = base_w55["base_ability_seconds"]
    out["base_uncertainty_seconds"] = base_w55["base_uncertainty_seconds"]
    out["effective_race_count"] = base_w55["effective_race_count"]
    out["profile_confidence"] = base_w55["profile_confidence"]
    out["early_position_ability"] = base_w55["early_position_ability"]
    out["late_speed_ability"] = base_w55["late_speed_ability"]
    out["supporting_race_ids_json"] = base_w55["supporting_race_ids_json"]
    for axis in AXES:
        out[axis] = apt[axis]
    out["distance_aptitude_json"] = apt["distance_aptitude_json"]
    out["going_aptitude_json"] = apt["going_aptitude_json"]
    out["best_distance_band"] = out["distance_aptitude_json"].map(_best_key)
    out["best_going_group"] = out["going_aptitude_json"].map(_best_key)
    out["recent_form_delta"] = out["mean3_figure_w55"] - out["base_ability_w55_seconds"]

    reference = np.sort(out.loc[(out["is_active"] == 1) & (out["n_runs"] >= MIN_RUNS_FOR_REFERENCE), "base_ability_w55_seconds"].dropna().to_numpy())
    ability = out["base_ability_w55_seconds"].to_numpy(dtype=float)
    out["ability_percentile"] = np.where(np.isfinite(ability) & (len(reference) > 0),
                                         100.0 * np.searchsorted(reference, np.nan_to_num(ability), side="right") / max(len(reference), 1), np.nan)
    out = out.reset_index().rename(columns={"index": "horse_id"})
    out["as_of_date"] = as_of.strftime("%Y-%m-%d")
    out["model_version"] = model_version
    for column in ("first_race_date", "last_race_date"):
        out[column] = out[column].dt.strftime("%Y-%m-%d")
    return out


def _open(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def latest_as_of(db_path: Path = DEFAULT_REVIEW_DB) -> str:
    connection = _open(db_path)
    try:
        row = connection.execute("SELECT MAX(as_of_date) FROM review_horse_ability_db").fetchone()
    finally:
        connection.close()
    if not row or row[0] is None:
        raise KeyError("review_horse_ability_db is empty. Run `python -m raceverse.review build` first.")
    return row[0]


def search_horses(query: str, db_path: Path = DEFAULT_REVIEW_DB, as_of: Optional[str] = None, limit: int = 20) -> pd.DataFrame:
    """馬名の部分一致、または horse_id の完全一致で検索(新しい出走順)。"""
    as_of = as_of or latest_as_of(db_path)
    connection = _open(db_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM review_horse_ability_db WHERE as_of_date=? AND (horse_name LIKE ? OR horse_id=?) "
            "ORDER BY last_race_date DESC LIMIT ?", connection, params=(as_of, f"%{query}%", query, int(limit)))
    finally:
        connection.close()


def top_horses(db_path: Path = DEFAULT_REVIEW_DB, as_of: Optional[str] = None, limit: int = 30, active_only: bool = True,
               min_runs: int = MIN_RUNS_FOR_REFERENCE, sex: Optional[str] = None, surface_distance: Optional[str] = None) -> pd.DataFrame:
    """基礎能力(斤量補正)の上位。surface_distance は 'sprint'/'mile'/'middle'/'long' で、その距離区分の履歴がある馬に絞る。"""
    as_of = as_of or latest_as_of(db_path)
    clauses, params = ["as_of_date=?", "n_runs>=?"], [as_of, int(min_runs)]
    if active_only:
        clauses.append("is_active=1")
    if sex:
        clauses.append("sex=?")
        params.append(sex)
    if surface_distance:
        clauses.append("distance_aptitude_json LIKE ?")
        params.append(f'%"{surface_distance}"%')
    connection = _open(db_path)
    try:
        return pd.read_sql_query(
            "SELECT horse_id, horse_name, sex, latest_age, n_runs, last_race_date, base_ability_w55_seconds, base_uncertainty_seconds, "
            "profile_confidence, ability_percentile, recent_form_delta, best_distance_band, best_going_group FROM review_horse_ability_db "
            f"WHERE {' AND '.join(clauses)} ORDER BY base_ability_w55_seconds DESC LIMIT ?", connection, params=params + [int(limit)])
    finally:
        connection.close()


def horse_card(horse_id: str, db_path: Path = DEFAULT_REVIEW_DB, as_of: Optional[str] = None) -> dict:
    """1頭の能力カード(JSON化できる辞書)。"""
    as_of = as_of or latest_as_of(db_path)
    connection = _open(db_path)
    try:
        row = pd.read_sql_query("SELECT * FROM review_horse_ability_db WHERE as_of_date=? AND horse_id=?", connection, params=(as_of, horse_id))
    finally:
        connection.close()
    if row.empty:
        raise KeyError(f"horse {horse_id} not found at as_of={as_of}")
    record = {k: (None if pd.isna(v) else v) for k, v in row.iloc[0].to_dict().items()}
    for key in ("recent_runs_json", "distance_aptitude_json", "going_aptitude_json", "supporting_race_ids_json"):
        if isinstance(record.get(key), str):
            record[key.replace("_json", "")] = json.loads(record.pop(key))
    return record
