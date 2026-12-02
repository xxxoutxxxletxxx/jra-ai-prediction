"""クラス辞書(仕様4.3-D)。

コード対応は NL_RA_RACE の実データ(賞金の中央値)と docs/race_class_mapping.md で確認済みのものだけを使う。
  JyokenInfoJyokenCD4: 701=新馬, 703=未勝利, 005=1勝(500万), 010=2勝(1000万), 016=3勝(1600万), 999=オープン
  GradeCD: A=G1, B=G2, C=G3, L=リステッド, D=グレード外重賞, E=特別(クラスは JyokenCD で決まる)
G1/G2/G3 の能力水準は厳密に単調ではないため、class_rank は「比較候補を列挙する順序」にだけ使い、
等級順位だけで優劣を断定しない。
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

CLASS_ORDER = {
    "newcomer": 0, "maiden": 1, "class1": 2, "class2": 3, "class3": 4,
    "open": 5, "listed": 6, "g3": 7, "g2": 8, "g1": 9,
}
RANK_TO_LABEL = {v: k for k, v in CLASS_ORDER.items()}
GRADED = {"g1", "g2", "g3"}
# 本番の予想・公開の対象クラス(2勝クラス以上の平地)。1勝クラス・未勝利・新馬は対象外。
PREDICTION_CLASSES = frozenset({"class2", "class3", "open", "listed", "g1", "g2", "g3"})

JYOKEN_TO_CLASS = {"701": "newcomer", "703": "maiden", "005": "class1", "010": "class2", "016": "class3", "999": "open"}
GRADE_TO_CLASS = {"A": "g1", "B": "g2", "C": "g3", "L": "listed", "D": "listed"}
AGE_COND = {"11": "2yo", "12": "3yo", "13": "3up", "14": "4up"}

ANCHOR_CLASS = "class1"
ANCHOR_AGE = "3up"


def class_label(grade: str, jyoken_codes: Tuple[str, ...]) -> Optional[str]:
    """jyoken_codes は (CD4, CD3, CD2, CD1, CD0) の順。最初に '000' 以外のコードを使う。"""
    grade = (grade or "").strip().upper()
    if grade in GRADE_TO_CLASS:
        return GRADE_TO_CLASS[grade]
    for code in jyoken_codes:
        code = (code or "").strip()
        if code and code != "000":
            return JYOKEN_TO_CLASS.get(code)
    return None


def add_class_columns(races: pd.DataFrame) -> pd.DataFrame:
    """races に class_label / class_rank / age_cond を付ける。未対応コードは NaN のまま(推測しない)。"""
    out = races.copy()
    codes = out[[f"JyokenInfoJyokenCD{i}" for i in (4, 3, 2, 1, 0)]].astype(str).to_numpy()
    grades = out["GradeCD"].fillna("").astype(str).to_numpy()
    labels = [class_label(g, tuple(row)) for g, row in zip(grades, codes)]
    out["class_label"] = labels
    out["class_rank"] = pd.Series(labels, index=out.index).map(CLASS_ORDER).astype(float)
    out["age_cond"] = out["JyokenInfoSyubetuCD"].astype(str).str.strip().map(AGE_COND).fillna("other")
    out["is_graded"] = out["class_label"].isin(GRADED)
    return out


def is_upper_class(target_rank: float, comparison_rank: float) -> bool:
    return bool(np.isfinite(target_rank) and np.isfinite(comparison_rank) and comparison_rank > target_rank)
