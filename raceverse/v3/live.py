"""本番予測へ渡す v3 特徴の構築(出馬表つき)。`--v3-features` を指定したときだけ使う(既定OFF)。

回顧の出力(`build_review`)と地方・海外走から、確定済みレース+出馬表の全走に対して v3 特徴を作る。
- 馬場(going): 4シナリオ分の列(v3_going_*_s1..s4, v3_apt_ev_s1..s4 等)を持つ。`select_scenario_columns` で1つのシナリオへ展開する。
- 位置(Formation)モデルは予測対象の期間(四半期)だけ再学習し、それより前の行は構築済みの `position.parquet` の値を使う(過去分は再計算しない)。
- ハロン戦・馬場の事前確率は、確定済みレースだけから学習するため、出馬表の結果は使わない。
注意: 構築済みキャッシュ(`python -m raceverse.v3.build`)は race.db の更新後に作り直すこと。キャッシュより新しい確定レースが
DBにあると、位置モデルの最新期間の学習データがその分だけ欠ける(予測自体は可能)。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from raceverse.config import DEFAULT_DB
from raceverse.v3.build import DEFAULT_OUT, build_from_frames
from raceverse.v3.data import load_track_cd
from raceverse.v3.external import (
    NON_JRA_DIRT_GRADE_SHADOW_COLUMNS,
    add_time_z,
    load_external_runs,
)
from raceverse.v3.going import select_scenario

LOGGER = logging.getLogger(__name__)

# ablation の E アーム(馬場4区分 + Formation + ハロン戦)に対応する列。reports/raceverse_v3/ を参照。
GOING_COLUMNS = ["v3_going_apt", "v3_going_n", "v3_going_se"]
FORMATION_COLUMNS = ["fm_pos_exp", "fm_pos_sd", "fm_pref", "fm_pos_shift", "fm_back_prob", "fm_inside_squeeze_prob", "fm_outside_stuck_prob",
                     "fm_push", "fm_pos_load", "fm_first_turn_m", "fm_front_share", "fm_turf_start", "fm_turf_start_m", "fm_turf_gate_x", "fm_gp"]
FURLONG_COLUMNS = ["v3_apt_f2", "v3_apt_f3", "v3_apt_f4", "v3_apt_f5p", "v3_apt_decel", "v3_apt_ev", "v3_apt_ev_se", "v3_p_decel", "v3_exp_furlongs"]
SCENARIO_PATTERNS = {"v3_apt_ev": "v3_apt_ev_s{g}", "v3_apt_ev_se": "v3_apt_ev_se_s{g}", "v3_p_decel": "v3_p_decel_s{g}",
                     "v3_exp_furlongs": "v3_exp_furlongs_s{g}"}
EXTERNAL_COLUMNS = [
    "v3_base_ability_ext", "v3_ext_gap", "v3_ext_weight", "v3_ext_last3",
    "v3_intl_g1_score", "v3_intl_g1_win_count", "v3_intl_hk_dubai_score",
    "v3_intl_best_time_z", "v3_intl_time_ref_n", "v3_intl_runs",
]
PRODUCTION_V3_COLUMNS = GOING_COLUMNS + FORMATION_COLUMNS + FURLONG_COLUMNS  # Ranker Model B は外部列を明示的に追加する


def position_refit_start(prediction_start: pd.Timestamp, first_train_month: str = "2017-01-01", refit_months: int = 3) -> pd.Timestamp:
    """予測日を含む再学習期間の開始月(`fit_predict_position` の期間割りと同じ)。"""
    starts = pd.date_range(first_train_month, prediction_start, freq=f"{refit_months}MS")
    return starts[-1] if len(starts) else pd.Timestamp(first_train_month)


REVIEW_HORSE_COLUMNS = ["race_id", "horse_id", "umaban", "finish", "first_corner_relative_position", "position_vs_gate_residual",
                        "absolute_speed_figure", "late_speed_vs_field_s"]
REVIEW_RACE_COLUMNS = ["race_id", "race_date", "track", "surface", "distance_m", "going", "field_size", "class_label", "laps_json",
                       "section_z_json", "lap_quality"]
REVIEW_PROFILE_COLUMNS = ["race_id", "horse_id", "base_ability_seconds", "observed_skill_seconds", "effective_race_count",
                          "early_position_ability"]


def review_tables_from_outputs(outputs) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """`build_review` の出力を、回顧DBから読む `load_review_tables` と同じ列(同じ名前)の3表にそろえる。

    出力には field_size など両方の表にある列があり、そのまま結合すると列名が衝突するため、DBに保存される列だけを取り出す。
    """
    tables = []
    for frame, columns in ((outputs.horse_features, REVIEW_HORSE_COLUMNS), (outputs.race_features, REVIEW_RACE_COLUMNS),
                           (outputs.pre_race_profiles, REVIEW_PROFILE_COLUMNS)):
        missing = [c for c in columns if c not in frame.columns]
        if missing:
            raise RuntimeError(f"review outputs missing columns: {missing}")
        tables.append(frame[columns].copy())
    return tables[0], tables[1], tables[2]


def build_live_v3_features(outputs, prediction_start: pd.Timestamp, db_path: Path = DEFAULT_DB,
                           cache_dir: Path = DEFAULT_OUT, include_local_grade_shadow: bool = False,
                           include_non_jra_dirt_grade_shadow: bool = False) -> pd.DataFrame:
    """outputs: `raceverse.review.pipeline.build_review` の出力(出馬表つき)。戻り値は race_id, horse_id と全 v3 列(馬場は4シナリオ分)。"""
    ext = add_time_z(load_external_runs(Path(db_path)))
    refit_from = position_refit_start(pd.Timestamp(prediction_start))
    horse, race, profile = review_tables_from_outputs(outputs)
    parts = build_from_frames(
        horse,
        race,
        profile,
        load_track_cd(Path(db_path)),
        ext,
        position_from=refit_from,
        include_local_grade_shadow=include_local_grade_shadow,
        include_non_jra_dirt_grade_shadow=include_non_jra_dirt_grade_shadow,
    )
    runs = parts["runs"]
    position = parts["position"]
    dates = runs[["race_id", "horse_id", "date"]]
    cached = cache_dir / "position.parquet"
    if cached.exists():
        old = pd.read_parquet(cached).merge(dates, on=["race_id", "horse_id"], how="inner")
        old = old[old["date"] < refit_from].drop(columns="date")
        new = position.merge(dates, on=["race_id", "horse_id"])
        new = new[new["date"] >= refit_from].drop(columns="date")
        position = pd.concat([old, new], ignore_index=True)
    else:
        LOGGER.warning("v3 position cache not found (%s): Formation features before %s are missing", cached, refit_from.date())
    frame = parts["going"].merge(parts["external"], on=["race_id", "horse_id"], how="left") \
        .merge(position, on=["race_id", "horse_id"], how="left").merge(parts["furlong"], on=["race_id", "horse_id"], how="left")
    going_actual = outputs.race_features[["race_id", "going"]].rename(columns={"going": "going_actual"})
    return frame.merge(going_actual, on="race_id", how="left")


def gate_non_jra_dirt_grade_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep non-JRA graded-dirt form active only for JRA dirt G1-G3 target rows."""
    required = {"surface", "race_class_label", *NON_JRA_DIRT_GRADE_SHADOW_COLUMNS}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Ranker dirt-grade inputs missing columns: {sorted(missing)}")

    dirt = frame["surface"].astype(str).str.lower().str.contains("dirt|ダート", regex=True)
    graded = frame["race_class_label"].astype(str).str.lower().isin({"g1", "g2", "g3"})
    active = dirt & graded
    result = frame.copy()
    result[NON_JRA_DIRT_GRADE_SHADOW_COLUMNS] = result[
        NON_JRA_DIRT_GRADE_SHADOW_COLUMNS
    ].apply(pd.to_numeric, errors="raise")
    missing_active = result.loc[active, NON_JRA_DIRT_GRADE_SHADOW_COLUMNS].isna()
    if missing_active.any().any():
        missing_rows = int(missing_active.any(axis=1).sum())
        missing_columns = missing_active.any(axis=0)
        LOGGER.warning(
            "Missing non-JRA graded-dirt features on %d active rows; treating absent history as zero: %s",
            missing_rows,
            missing_columns[missing_columns].index.tolist(),
        )
        result.loc[active, NON_JRA_DIRT_GRADE_SHADOW_COLUMNS] = (
            result.loc[active, NON_JRA_DIRT_GRADE_SHADOW_COLUMNS].fillna(0.0)
        )
    result.loc[~active, NON_JRA_DIRT_GRADE_SHADOW_COLUMNS] = 0.0
    return result


def select_scenario_columns(frame: pd.DataFrame, scenario) -> pd.DataFrame:
    """馬場シナリオ(スカラー 1..4、または行ごとの Series。確定馬場を渡せば学習行用)の列へ展開して返す(元の列は変更しない)。"""
    scenario_series = pd.Series(scenario, index=frame.index) if np.isscalar(scenario) else scenario
    out = frame.copy()
    selected = select_scenario(frame, scenario_series)
    for column in selected.columns:
        out[column] = selected[column].to_numpy()
    values = pd.to_numeric(scenario_series, errors="coerce").to_numpy(dtype=float)
    idx = np.clip(np.nan_to_num(values, nan=1).astype(int) - 1, 0, 3)
    for target, pattern in SCENARIO_PATTERNS.items():
        stacked = np.stack([frame[pattern.format(g=g)].to_numpy(dtype=float) for g in (1, 2, 3, 4)], axis=1)
        out[target] = np.where(np.isin(values, [1, 2, 3, 4]), stacked[np.arange(len(frame)), idx], np.nan)
    return out


def attach_v3_features(training: pd.DataFrame, upcoming: pd.DataFrame, v3: pd.DataFrame, scenario: Optional[int],
                       columns=None) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """学習行は各走の実際の馬場、出馬表は指定した馬場シナリオ(None なら race ごとの公表済みの馬場。無効なら良)で v3 列を結合する。"""
    columns = list(columns or PRODUCTION_V3_COLUMNS)
    keys = ["race_id", "horse_id"]
    v3 = v3.drop_duplicates(keys)
    train_v3 = select_scenario_columns(v3, v3["going_actual"])
    if scenario is None:
        published = v3["going_actual"].where(v3["going_actual"].isin([1, 2, 3, 4]), 1)
        up_v3 = select_scenario_columns(v3, published)
    else:
        up_v3 = select_scenario_columns(v3, int(scenario))
    missing = [c for c in columns if c not in train_v3.columns]
    if missing:
        raise RuntimeError(f"v3 features missing columns: {missing}")
    merged_training = training.drop(columns=[c for c in columns if c in training.columns]).merge(train_v3[keys + columns], on=keys, how="left")
    merged_upcoming = upcoming.drop(columns=[c for c in columns if c in upcoming.columns]).merge(up_v3[keys + columns], on=keys, how="left")
    if len(merged_upcoming) and merged_upcoming[columns].isna().all(axis=1).all():
        raise RuntimeError("v3 features joined nothing for the upcoming races (check race_id/horse_id format)")
    if len(merged_training) != len(training) or len(merged_upcoming) != len(upcoming):
        raise RuntimeError("v3 feature join changed the row count (duplicate keys)")
    return merged_training, merged_upcoming, columns
