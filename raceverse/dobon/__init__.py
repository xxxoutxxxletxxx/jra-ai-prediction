"""ドボン条件(調教・去勢明け・骨折明け・コース/馬場替わり・枠・持ち時計・急昇格・馬場バイアス)の as-of 特徴量とA/Bテスト用ハーネス。

特徴量は馬×レースごとに「対象レース発走日より前の走・調教だけ」と「出馬表の時点で分かる今走の条件」から作る。
既存の本番モデルB(115特徴量)は変更せず、`FEATURE_GROUPS` のグループ単位で追加してA/Bテストする。
"""

from raceverse.dobon.groups import ALL_FEATURES, FEATURE_GROUPS, GROUP_LABELS, INTRADAY_GROUPS, PRERACE_GROUPS  # noqa: F401
