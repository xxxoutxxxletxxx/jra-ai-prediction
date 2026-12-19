"""v3 特徴の一括構築: python -m raceverse.v3.build [--out DIR] [--rebuild going,external,position,furlong]

出力(既定 data/cache/raceverse_v3/、git管理外):
  going.parquet     馬×走  v3_going_{apt,n,se}_s1..s4(馬場シナリオ別)
  external.parquet  馬×走  v3_base_ability_ext, v3_ext_*(地方・海外チャネル)
  position.parquet  馬×走  fm_*(Formation: 位置の確率分布・包まれ/取れない確率・位置取り負荷)  + position_pred.parquet(検証用の予測)
  furlong.parquet   馬×走  v3_apt_*(ハロン戦適性) + v3_apt_ev_s1..s4 / v3_apt_ev(確定馬場) + v3_p_decel_s*, v3_exp_furlongs_s*
  races.parquet     レース  furlong_class, accel_sections, ハロン戦の事前確率 p_*, p{g}_*, 基準確率 pb_*, 馬場の事前確率 going_p1..p4
各段階のコードは「対象日(月)より前の情報だけ」で作る。reviewテーブルの代わりに `build_review` の出力を渡せば、出馬表つきの本番構築にも使える。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from raceverse.config import ROOT
from raceverse.v3 import V3_VERSION, external, furlong, going, position
from raceverse.v3.data import build_runs, load_review_tables, load_track_cd

DEFAULT_OUT = ROOT / "data" / "cache" / "raceverse_v3"
COMPONENTS = ("going", "external", "position", "furlong")


def _log(message: str) -> None:
    print(f"[v3 {time.strftime('%H:%M:%S')}] {message}", flush=True)


def build_position(runs: pd.DataFrame, predict_from: Optional[pd.Timestamp] = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hist = position.horse_position_history(runs)
    frame = runs.merge(hist, on=["race_id", "horse_id"], how="left")
    frame = position.add_turf_start(position.add_race_context(frame))
    pred = position.fit_predict_position(frame, predict_from=predict_from)
    features = position.formation_features(frame, pred)
    sidecar = pred.assign(race_id=frame["race_id"].to_numpy(), horse_id=frame["horse_id"].to_numpy())
    return features, sidecar, frame[["race_id", "horse_id", "pref", "field_size"]]


def build_furlong(runs: pd.DataFrame, race: pd.DataFrame, pref_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    classes = furlong.classify_races(race)
    race_tbl = runs.drop_duplicates("race_id")[["race_id", "date", "track", "surf_idx", "distance_m", "first_turn_m", "field_size",
                                                "going", "class_label"]].merge(classes, on="race_id", how="left")
    stats = furlong.race_field_stats(pref_frame)
    prior, prior_base = furlong.fit_predict_prior(race_tbl, stats)
    with_class = runs.merge(classes, on="race_id", how="left")
    apt, _ = furlong.furlong_aptitude(with_class)
    ev = apt[["race_id", "horse_id"]].copy()
    actual = furlong.expected_aptitude(apt, prior, None)
    ev["v3_apt_ev"], ev["v3_apt_ev_se"] = actual["v3_apt_ev"].to_numpy(), actual["v3_apt_ev_se"].to_numpy()
    ev["v3_p_decel"], ev["v3_exp_furlongs"] = actual["v3_p_decel"].to_numpy(), actual["v3_exp_furlongs"].to_numpy()
    for g in (1, 2, 3, 4):
        s = furlong.expected_aptitude(apt, prior, g)
        for name in ("v3_apt_ev", "v3_apt_ev_se", "v3_p_decel", "v3_exp_furlongs"):
            ev[f"{name}_s{g}"] = s[name].to_numpy()
    horse_cols = apt.drop(columns=[c for c in apt.columns if c.endswith("_se")])
    features = horse_cols.merge(ev, on=["race_id", "horse_id"])
    races = classes.merge(prior, on="race_id", how="left").merge(prior_base, on="race_id", how="left")
    return features, races


def build_from_frames(horse: pd.DataFrame, race: pd.DataFrame, profile: pd.DataFrame, track_cd: pd.DataFrame, ext: pd.DataFrame,
                      position_from: Optional[pd.Timestamp] = None,
                      include_local_grade_shadow: bool = False,
                      include_non_jra_dirt_grade_shadow: bool = False) -> dict:
    """回顧テーブル相当の3表(DBでも `build_review` の出力でも可)と地方・海外走から、全成分を作る。
    position_from を渡すと位置モデルはその期間以降だけ作る(それ以前の行は NaN。本番では構築済みの値と結合して使う)。"""
    runs = build_runs(horse, race, profile, track_cd)
    calibration = external.monthly_calibration(ext, runs)
    position_features, position_pred, pref_frame = build_position(runs, position_from)
    furlong_features, races = build_furlong(runs, race, pref_frame)
    races = races.merge(going.going_prior(runs.drop_duplicates("race_id")), on="race_id", how="left")
    return {"runs": runs, "going": going.going_scenario_features(runs),
            "external": external.profile_with_external(runs, ext, calibration,
                                                       include_local_grade_shadow=include_local_grade_shadow,
                                                       include_non_jra_dirt_grade_shadow=include_non_jra_dirt_grade_shadow),
            "external_calibration": calibration, "position": position_features, "position_pred": position_pred,
            "position_pref": pref_frame, "furlong": furlong_features, "races": races}


def build_all(out_dir: Path = DEFAULT_OUT, rebuild: Iterable[str] = COMPONENTS, db_review: Optional[Path] = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rebuild = set(rebuild)
    _log("load review tables")
    horse, race, profile = load_review_tables(db_review) if db_review else load_review_tables()
    runs = build_runs(horse, race, profile, load_track_cd())
    meta = {"version": V3_VERSION, "runs": int(len(runs)), "built": {}}
    path = lambda name: out_dir / f"{name}.parquet"  # noqa: E731

    if "going" in rebuild or not path("going").exists():
        _log("going scenarios")
        going.going_scenario_features(runs).to_parquet(path("going"))
        meta["built"]["going"] = True
    races_going = going.going_prior(runs.drop_duplicates("race_id"))
    races_going.to_parquet(path("going_prior"))

    if "external" in rebuild or not path("external").exists():
        _log("external (local/overseas) channel")
        ext = external.add_time_z(external.load_external_runs())
        calibration = external.monthly_calibration(ext, runs)
        external.profile_with_external(runs, ext, calibration).to_parquet(path("external"))
        calibration.to_parquet(path("external_calibration"))
        ext.to_parquet(path("external_runs"))
        meta["built"]["external"] = True

    if "position" in rebuild or not path("position").exists():
        _log("position (Formation) models: this takes ~10 minutes")
        features, sidecar, pref_frame = build_position(runs)
        features.to_parquet(path("position"))
        sidecar.to_parquet(path("position_pred"))
        pref_frame.to_parquet(path("position_pref"))
        meta["built"]["position"] = True

    if "furlong" in rebuild or not path("furlong").exists():
        _log("furlong classes / aptitude / prior")
        features, races = build_furlong(runs, race, pd.read_parquet(path("position_pref")))
        features.to_parquet(path("furlong"))
        races.merge(races_going, on="race_id", how="left").to_parquet(path("races"))
        meta["built"]["furlong"] = True
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(f"done: {meta}")
    return meta


def load_features(out_dir: Path = DEFAULT_OUT) -> pd.DataFrame:
    """馬×走の v3 特徴(going 以外は全シナリオ共通列も含む)を race_id, horse_id で結合して返す。"""
    frame = pd.read_parquet(out_dir / "going.parquet")
    for name in ("external", "position", "furlong"):
        frame = frame.merge(pd.read_parquet(out_dir / f"{name}.parquet"), on=["race_id", "horse_id"], how="left")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="RACEVERSE 回顧v3 特徴の構築")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--rebuild", default="going,external,position,furlong", help="再構築する成分(カンマ区切り)。既にある成分は省略すると再利用")
    parser.add_argument("--review-db", type=Path, default=None)
    args = parser.parse_args()
    build_all(args.out, [c for c in args.rebuild.split(",") if c], args.review_db)


if __name__ == "__main__":
    main()
