"""JRA-VAN コーナー通過順位の原文パーサー。

原文の例: '(*3,5)(1,7)4(8,10)-12'
  ( )      横並びの馬群。括弧内は内→外の順(実データで検証: 括弧内の並びは第1角で枠番昇順が90.6%、第4角で67.4%。
           括弧外のカンマ隣接は約56%で偶然水準。scripts/inner_outer_symbol_validation.py)
  , - =    括弧外の隣接馬(群)との間隔の順序尺度。馬身への換算は仕様未確認のため行わない。
  *        先頭を示す記号。順序情報としては使わない。
括弧の外にある馬は単独の行(横に並ぶ馬なし)として扱う。絶対レーン(内ラチから何頭目か)は原文から確定できない。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

_TOKEN = re.compile(r"(\d+)|([(),\-=*])")
GAP_LEVEL = {",": 1, "-": 2, "=": 3}


@dataclass(frozen=True)
class CornerRow:
    umaban: int
    row_index: int          # 前から数えた行(群)の番号(0始まり)
    rank_in_row: int        # 行内の内→外の順位(1が最内)
    row_size: int           # 行の頭数
    gap_before: Optional[int]  # 1つ前の行との間隔の順序尺度(先頭行はNone、括弧内は使わない)


def parse_corner_text(text: Optional[str]) -> List[CornerRow]:
    """原文を行(横並びの群)単位に分解する。数字以外の想定外文字や重複馬番があるときは空リストを返す。"""
    if not text or not str(text).strip():
        return []
    raw = str(text).strip()
    if re.search(r"[^0-9(),\-=*\s]", raw):
        return []
    rows: List[List[int]] = []
    gaps: List[Optional[int]] = []
    in_paren = False
    current: List[int] = []
    pending: Optional[int] = None
    for number, symbol in _TOKEN.findall(raw):
        if number:
            if in_paren:
                current.append(int(number))
            else:
                rows.append([int(number)])
                gaps.append(None if len(rows) == 1 else (1 if pending is None else pending))
                pending = None
        elif symbol == "(":
            if in_paren:
                return []
            in_paren, current = True, []
        elif symbol == ")":
            if not in_paren or not current:
                return []
            rows.append(current)
            gaps.append(None if len(rows) == 1 else (1 if pending is None else pending))
            in_paren, current, pending = False, [], None
        elif not in_paren and symbol in GAP_LEVEL:
            pending = max(pending or 0, GAP_LEVEL[symbol])
    if in_paren:
        return []
    flat = [n for row in rows for n in row]
    if len(flat) != len(set(flat)):
        return []
    out: List[CornerRow] = []
    for index, (row, gap) in enumerate(zip(rows, gaps)):
        for rank, umaban in enumerate(row, start=1):
            out.append(CornerRow(umaban, index, rank, len(row), gap))
    return out
