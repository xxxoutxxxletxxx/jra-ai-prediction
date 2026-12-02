"""本番予測へ渡す回顧特徴の一括構築(出馬表つき)。

`load_review_data(upcoming_from=...)` で、予測対象の未確定レース(結果なし)を確定済みレースと同じ表に載せ、`build_review` を通して
`pre_race_features_from_outputs` で `rv_*` を作る。確定済みレースの特徴と同じコード・同じ定義(過去走だけ)なので、
ablation で検証した特徴と一致する。出馬表の走は時計指数がNaNになるだけで、過去走由来の特徴には影響しない。

注意:
- 予測窓の中で同じ馬が2回走る場合(土日の連戦など)、窓内の先の走は結果が無いので、後の走の「直前走」特徴はその前の確定走になる。
- 予測窓より前のレースの確定結果がDBに入っていること(`race.db` の更新後に実行する)。所要時間は全期間の構築と同じ(約7分)。
- 馬場適性(`rv_going_apt*`)は当日の馬場状態コードを使うため本番の列には含めない(`features.PRODUCTION_COLUMNS`)。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple

import pandas as pd

from raceverse.config import DEFAULT_DB
from raceverse.review.adapters import load_review_data
from raceverse.review.features import PRODUCTION_COLUMNS, pre_race_features_from_outputs
from raceverse.review.pipeline import DEFAULT_FIRST_FIGURE_MONTH, build_review

LOGGER = logging.getLogger(__name__)


def build_live_review_outputs(prediction_start: pd.Timestamp, db_path: Path = DEFAULT_DB, min_year: int = 2015,
                              first_figure_month: str = DEFAULT_FIRST_FIGURE_MONTH):
    """確定済みレース全体 + prediction_start 以降の出馬表 の回顧出力(ReviewOutputs)。rv_* と v3 特徴で共有する(再計算しない)。"""
    data = load_review_data(Path(db_path), min_year, upcoming_from=pd.Timestamp(prediction_start))
    outputs = build_review(data, first_figure_month)
    LOGGER.info("review features: races=%d runs=%d (%.0fs)", len(outputs.race_features), len(outputs.horse_features),
                outputs.notes.get("elapsed_seconds", 0.0))
    return outputs


def build_live_review_features(prediction_start: pd.Timestamp, db_path: Path = DEFAULT_DB, min_year: int = 2015,
                               columns: Optional[Sequence[str]] = None,
                               first_figure_month: str = DEFAULT_FIRST_FIGURE_MONTH, outputs=None) -> pd.DataFrame:
    """確定済みレース全体 + prediction_start 以降の出馬表 の `rv_*` 特徴(race_id, horse_id, 各特徴)。outputs を渡すと再構築しない。"""
    outputs = outputs if outputs is not None else build_live_review_outputs(prediction_start, db_path, min_year, first_figure_month)
    return pre_race_features_from_outputs(outputs, list(columns or PRODUCTION_COLUMNS))


def attach_review_features(training: pd.DataFrame, upcoming: pd.DataFrame, review: pd.DataFrame,
                           columns: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame, list]:
    """学習・予測フレームへ rv_* を (race_id, horse_id) で結合する。

    結合できなかった行(回顧側に無い走)は NaN のまま(学習時の中央値補完に任せる)。予測対象が1行も結合できなければ例外
    (レースID/馬IDの形式ずれや、出馬表が回顧側に載っていない状態で黙って欠損のまま予測しない)。
    """
    columns = list(columns)
    missing = [c for c in columns if c not in review.columns]
    if missing:
        raise RuntimeError(f"review features missing columns: {missing}")
    keys = ["race_id", "horse_id"]
    unique = review.drop_duplicates(keys)
    merged_training = training.drop(columns=[c for c in columns if c in training.columns]).merge(unique[keys + columns], on=keys, how="left")
    merged_upcoming = upcoming.drop(columns=[c for c in columns if c in upcoming.columns]).merge(unique[keys + columns], on=keys, how="left")
    if len(merged_upcoming) and merged_upcoming[columns].isna().all(axis=1).all():
        raise RuntimeError("review features joined nothing for the upcoming races (check race_id/horse_id format and the card load)")
    if len(merged_training) != len(training) or len(merged_upcoming) != len(upcoming):
        raise RuntimeError("review feature join changed the row count (duplicate keys)")
    return merged_training, merged_upcoming, columns
