"""不利情報の正規化(仕様4.5)。

このリポジトリ/DBには不利情報DBが存在しない(docs/review_data_audit.md)。そのため:
  - 外部の不利レコード(DataFrame)を review_incidents スキーマへ正規化する入口だけを用意する。
  - ソースが無い間、incident_count / incident_types は 0 ではなく NULL(未取得)として出力する。
  - estimated_loss_seconds は未校正のため常にNULL。固定の損失秒数は採用しない(仕様)。
  - 位置取り・出遅れ・外回りなど他の特徴と二重計上しない。不利は独立した特徴群として扱う。
"""

from __future__ import annotations

import json
from typing import Optional

import numpy as np
import pandas as pd

INCIDENT_TYPES = ("slow_start", "bumped", "stumbled", "blocked", "course_change", "wide_trip", "pulling", "other")
PHASES = ("start", "early", "middle", "corner3", "corner4", "stretch", "unknown")
INCIDENT_COLUMNS = [
    "race_id", "horse_id", "incident_id", "incident_type", "phase", "source_text", "source_id", "severity_raw",
    "observed_or_inferred", "incident_probability", "estimated_loss_seconds", "loss_std_seconds", "parser_version",
]
PARSER_VERSION = "incident_v1_passthrough"


def normalize_incidents(raw: Optional[pd.DataFrame]) -> pd.DataFrame:
    """race_id, horse_id, incident_type を必須とする外部レコードを正規化。未知の種類は 'other'、区間不明は 'unknown'。"""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=INCIDENT_COLUMNS)
    missing = {"race_id", "horse_id", "incident_type"} - set(raw.columns)
    if missing:
        raise ValueError(f"incident source is missing required columns: {sorted(missing)}")
    out = raw.copy()
    out["incident_type"] = out["incident_type"].where(out["incident_type"].isin(INCIDENT_TYPES), "other")
    out["phase"] = out["phase"].where(out["phase"].isin(PHASES), "unknown") if "phase" in out else "unknown"
    for column in INCIDENT_COLUMNS:
        if column not in out.columns:
            out[column] = np.nan
    out["observed_or_inferred"] = out["observed_or_inferred"].fillna("observed")
    out["estimated_loss_seconds"] = np.nan
    out["loss_std_seconds"] = np.nan
    out["parser_version"] = PARSER_VERSION
    out["incident_id"] = out["incident_id"].where(out["incident_id"].notna(), out.groupby(["race_id", "horse_id"]).cumcount())
    return out[INCIDENT_COLUMNS].reset_index(drop=True)


def incident_features(runs: pd.DataFrame, incidents: pd.DataFrame, source_available: bool) -> pd.DataFrame:
    """馬×レースの不利特徴。ソースが無ければ NULL(0にしない)。ソースがあり記録が無い馬は 0件。"""
    out = runs[["race_id", "horse_id"]].copy()
    if not source_available:
        out["incident_count"] = np.nan
        out["incident_types_json"] = None
        return out
    counts = incidents.groupby(["race_id", "horse_id"]).agg(
        incident_count=("incident_id", "size"),
        incident_types_json=("incident_type", lambda s: json.dumps(sorted(set(s)))),
    ).reset_index()
    out = out.merge(counts, on=["race_id", "horse_id"], how="left")
    out["incident_count"] = out["incident_count"].fillna(0)
    return out
