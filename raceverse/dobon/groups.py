"""特徴量グループの定義(名前だけ。計算は `workouts.py` / `history.py` / `bias.py`)。

ドボン条件との対応:
  train     明確に調教が悪い                         坂路・ウッドの直前調教(同期間の全馬との比較・自己比較)
  geld      去勢明け(馬体重は前走までの履歴)         出馬表で分かる性別の変化と前走までの体重推移
  geldw     去勢明けで当日馬体重減                    当日馬体重(発走前日までの予想では取得できない=当日専用)
  layoff    骨折明け(代理)                          故障理由を記録したDBが無いため、競走中止・長期休養・急落からの代理指標
  venue     実績が特定の競馬場だけ                    今走の競馬場での過去実績・経験なし
  surface   芝/ダートの適性違い                      今走の芝ダでの過去実績・芝↔ダ替わり
  dirtin    ダート内枠が苦手(砂被り)                 ダート×内枠での過去実績・脚質との組合せ
  draw      中京ダート13番以降などの不利な馬番          馬番別の過去コース成績(中京ダート13番以降のルール列つき)
  time      持ちタイム不足                          同条件の過去最高の時計指数と今走クラスの勝ち馬水準との差
  promo     条件戦から重賞へ急昇格                    クラスの急上昇・連勝・着差・時計の裏付け・ハンデ戦
  bias      内有利馬場なのに外枠(前日までの傾向)       同競馬場・同馬場の直近開催日の内外成績差と今走の枠
  biasd     内有利馬場なのに外枠(当日の先行レース)     同日の発走済みレースの内外成績差(当日専用)
"""

from __future__ import annotations

from typing import Dict, List

FEATURE_GROUPS: Dict[str, List[str]] = {
    "train": [
        "tr_h_n14", "tr_h_n28", "tr_h_days_since", "tr_h_best4f_z", "tr_h_best1f_z", "tr_h_last4f_z", "tr_h_last1f_z",
        "tr_h_accel", "tr_h_vs_self", "tr_w_n14", "tr_w_best4f_z", "tr_w_best1f_z", "tr_w_last1f_z",
        "tr_any_n14", "tr_best_z", "tr_best1f_z", "tr_bad_flag",
    ],
    "geld": ["gd_is", "gd_first", "gd_runs_since", "gd_layoff_days", "bw_prev", "bw_prev_delta", "bw_prev_vs_mean5"],
    "geldw": ["bw_today", "bw_today_delta", "bw_today_delta_pct", "gd_first_x_today_loss", "gd_today_loss_flag"],
    "layoff": ["fx_layoff_days", "fx_long_layoff", "fx_last_dnf", "fx_dnf_layoff_days", "fx_n_dnf_730", "fx_prev_collapse", "fx_n_long_layoff_730", "fx_proxy_flag"],
    "venue": ["vn_n", "vn_n_surface", "vn_share", "vn_rel_gap", "vn_new", "vn_last_same", "vn_single_other"],
    "surface": ["sf_n", "sf_share", "sf_rel_gap", "sf_new", "sf_switch", "sf_last3_share"],
    "dirtin": ["di_today", "di_inner_n", "di_outer_n", "di_inner_rel", "di_outer_rel", "di_gap", "di_penalty", "di_front_share", "di_today_x_nonfront"],
    "draw": ["cw_flag", "cw_umaban13", "cw_course_gap", "cw_course_n"],
    "time": ["tm_n_cond", "tm_best_fig_cond", "tm_best3_fig_cond", "tm_class_ref", "tm_gap", "tm_gap3", "tm_gap_z", "tm_short_flag"],
    "promo": [
        "pm_level_today", "pm_level_last", "pm_level_max3", "pm_jump", "pm_jump_max3", "pm_graded", "pm_handicap", "pm_win_streak",
        "pm_last_win_margin_s", "pm_last_fig_gap", "pm_rush_flag",
    ],
    "bias": ["ib_prev", "ib_prev_n", "ib_gate_penalty_prev", "ib_flag_prev", "gate_pos"],
    "biasd": ["ib_day", "ib_day_n", "ib_gate_penalty_day", "ib_flag_day"],
}
GROUP_LABELS: Dict[str, str] = {
    "train": "調教", "geld": "去勢明け", "geldw": "去勢明け当日体重", "layoff": "骨折明け(代理)", "venue": "競馬場替わり",
    "surface": "芝ダ替わり", "dirtin": "ダート内枠", "draw": "枠・馬番(中京ダ13番〜)", "time": "持ちタイム", "promo": "急昇格",
    "bias": "内有利×外枠(前日まで)", "biasd": "内有利×外枠(当日)",
}
INTRADAY_GROUPS = ("geldw", "biasd")
PRERACE_GROUPS = tuple(g for g in FEATURE_GROUPS if g not in INTRADAY_GROUPS)
ALL_FEATURES: List[str] = [name for names in FEATURE_GROUPS.values() for name in names]

if len(ALL_FEATURES) != len(set(ALL_FEATURES)):
    raise RuntimeError("feature names must be unique across groups")


def group_features(groups) -> List[str]:
    return [name for group in groups for name in FEATURE_GROUPS[group]]
