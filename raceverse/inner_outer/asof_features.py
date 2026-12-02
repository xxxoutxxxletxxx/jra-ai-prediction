"""過去走の回顧事実を、予測対象レース発走日より前の走だけで集約した特徴量(as-of)。

各馬の過去の平地出走を (日付, race_id) 順に並べ、直前1走(last1)と直近3走の加重平均(w3: 重み 0.5/0.3/0.2、欠損は除いて再正規化)を作る。
対象レース自身の結果・同日の回顧は一切含まない(shift で過去走だけを参照)。
特徴量は4グループに分け、`FEATURE_GROUPS` のキーごとに個別にON/OFFできる。
  A1 bias   内外バイアス(日別ペア残差)とそれを受けた/受けなかった度合い
  A2 lane   走行位置の代理(馬群内の内→外順位、下限レーン)。実測レーンではない
  A3 dist   コーナー距離ロスの下限(レーン下限からの幾何近似)
  A4 incid  進路不利の代理(包まれ・外振り)。不利DBが無いため実際の不利ではない
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

WEIGHTS = (0.5, 0.3, 0.2)

# (出力名, 元の列) 。出力は `<name>_last1` と `<name>_w3`。
GROUP_SOURCES: Dict[str, List[tuple]] = {
    "bias": [("ob_bias", "track_bias_inner_outer"), ("ob_benefit_grp", "benefit_grp"), ("ob_benefit_gate", "benefit_gate")],
    "lane": [("la_lb_mean", "grp_lane_lb_mean"), ("la_lb_max", "grp_lane_lb_max"), ("la_rel_c4", "grp_rel_c4"),
             ("la_outer_c4", "grp_outer_c4"), ("la_shift", "grp_shift_c34"), ("la_gate_minus_grp", "gate_minus_grp")],
    "dist": [("ed_total", "ed_total_lb_m"), ("ed_c34", "ed_c34_lb_m"), ("ed_rel", "ed_rel_lb_m")],
    "incid": [("bx_c4", "grp_boxed_c4"), ("bx_frac", "bx_frac_proxy"), ("bx_wide_c4", "grp_wide_c4")],
}
# last1 のみ追加する補助列(信頼度・標本数・利用可能走数)
EXTRA_COLUMNS = {"bias": ["ob_conf_last1", "ob_n_last1"], "lane": ["la_n3"], "dist": ["ed_n3"], "incid": ["bx_n3"]}
PRESENCE_SOURCE = {"lane": "grp_lane_lb_mean", "dist": "ed_total_lb_m", "incid": "bx_frac_proxy"}


def feature_group_columns() -> Dict[str, List[str]]:
    columns: Dict[str, List[str]] = {}
    for group, sources in GROUP_SOURCES.items():
        names = []
        for name, _ in sources:
            names += [f"{name}_last1", f"{name}_w3"]
        columns[group] = names + EXTRA_COLUMNS[group]
    return columns


FEATURE_GROUPS = feature_group_columns()


def _weighted_recent(lags: List[np.ndarray]) -> np.ndarray:
    values = np.column_stack(lags)
    weights = np.array(WEIGHTS[: values.shape[1]])
    valid = np.isfinite(values)
    numerator = np.where(valid, values, 0.0) @ weights
    denominator = valid @ weights
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def build_asof_features(runs: pd.DataFrame) -> pd.DataFrame:
    """runs: run_facts の出力(全平地出走)。戻り値: (race_id, horse_id) ごとの全グループの特徴量。"""
    frame = runs.sort_values(["horse_id", "date", "race_id"]).reset_index(drop=True)
    first_rel = frame[[f"grp_rel_c{c}" for c in (1, 2, 3, 4)]].bfill(axis=1).iloc[:, 0]
    frame["gate_minus_grp"] = frame["gate_rel"] - first_rel
    by_horse = frame.groupby("horse_id", sort=False)
    out = frame[["race_id", "horse_id"]].copy()
    for group, sources in GROUP_SOURCES.items():
        for name, source in sources:
            lags = [by_horse[source].shift(lag).to_numpy(dtype=float) for lag in (1, 2, 3)]
            out[f"{name}_last1"] = lags[0]
            out[f"{name}_w3"] = _weighted_recent(lags)
        if group == "bias":
            out["ob_conf_last1"] = by_horse["track_bias_confidence"].shift(1).to_numpy(dtype=float)
            out["ob_n_last1"] = by_horse["track_bias_sample_size"].shift(1).to_numpy(dtype=float)
        else:
            source = PRESENCE_SOURCE[group]
            present = np.column_stack([np.isfinite(by_horse[source].shift(lag).to_numpy(dtype=float)) for lag in (1, 2, 3)])
            counts = present.sum(axis=1).astype(float)
            out[{"lane": "la_n3", "dist": "ed_n3", "incid": "bx_n3"}[group]] = counts
    return out
