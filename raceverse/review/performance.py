"""上がり3Fと補正済みパフォーマンス(仕様4.4 / 4.6)。

late_speed_seconds       = reference_last3f - adjusted_last3f       正 = 速い
  reference_last3f: 対象月より前の同条件・同クラスのレース後3F(Ridge, log)。adjusted は馬場差を同率で補正。
  前半の流れ(ペース)の影響は補正していない(各馬の前半負荷は観測できない)ため信頼度は低い。
late_speed_vs_field_s    = そのレースの出走馬の上がり3F中央値 - 当該馬の上がり3F   同一レース内の比較でペースを共有するため頑健
performance_seconds      = absolute_speed_figure(共通アンカー基準の補正走破時計。大きいほど強い)
review_adjusted_performance = performance_seconds + estimated_external_loss - estimated_external_advantage
  不利の秒数は未校正のためNULL。NULLのまま performance_seconds を引き継ぎ、incident_adjusted=0 を明示する(0秒確定にしない)。
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from raceverse.review.speed_figure import walk_forward_reference


def late_speed_features(runs: pd.DataFrame, races: pd.DataFrame, race_ref: pd.DataFrame, first_month: pd.Timestamp) -> pd.DataFrame:
    ref = walk_forward_reference(races, "race_last3f_sec", first_month)
    l3 = pd.DataFrame({"race_id": races["race_id"].to_numpy(), "ref_last3f_s": np.exp(ref["ref_class_log"].to_numpy())})
    l3 = l3.merge(race_ref[["race_id", "variant_review_log"]], on="race_id", how="left")
    l3["variant_last3f_s"] = l3["ref_last3f_s"] * np.expm1(l3["variant_review_log"])
    frame = runs[["race_id", "horse_id", "last3f_sec"]].merge(l3[["race_id", "ref_last3f_s", "variant_last3f_s"]], on="race_id", how="left")
    frame["adjusted_last3f_s"] = frame["last3f_sec"] - frame["variant_last3f_s"]
    frame["late_speed_seconds"] = frame["ref_last3f_s"] - frame["adjusted_last3f_s"]
    field_median = frame.groupby("race_id")["last3f_sec"].transform("median")
    frame["late_speed_vs_field_s"] = field_median - frame["last3f_sec"]
    return frame[["race_id", "horse_id", "last3f_sec", "adjusted_last3f_s", "late_speed_seconds", "late_speed_vs_field_s"]]


def assemble_horse_race_review(runs: pd.DataFrame, figures: pd.DataFrame, positions: pd.DataFrame, position_residual: pd.Series,
                               late: pd.DataFrame, incidents: pd.DataFrame, feature_version: str) -> pd.DataFrame:
    key = ["race_id", "horse_id"]
    base = runs[key + ["umaban", "finish", "age", "weight_carried", "field_size"]].copy()
    base["position_vs_gate_residual"] = position_residual.to_numpy()
    out = base.merge(figures.drop(columns=["finish"]), on=key, how="left")
    out = out.merge(positions, on=key, how="left").merge(late, on=key, how="left").merge(incidents, on=key, how="left")
    out["performance_seconds"] = out["absolute_speed_figure"]
    out["estimated_external_loss_seconds"] = np.nan
    out["estimated_external_advantage_seconds"] = np.nan
    out["loss_std_seconds"] = np.nan
    out["review_adjusted_performance"] = out["performance_seconds"]
    out["incident_adjusted"] = 0
    out["performance_uncertainty"] = out["speed_figure_uncertainty"]
    out["feature_version"] = feature_version
    out["provenance_json"] = [
        json.dumps({"ref_n": int(n) if np.isfinite(n) else None, "incident_source": bool(np.isfinite(c))})
        for n, c in zip(out["n_ref_cell"].to_numpy(), out["incident_count"].to_numpy())
    ]
    return out
