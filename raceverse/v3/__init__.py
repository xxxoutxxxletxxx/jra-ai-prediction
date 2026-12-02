"""RACEVERSE 回顧v3: 馬場4区分・地方海外チャネル・枠順/位置取り・ハロン戦(持続距離)。

既存の回顧v2・Ranker・RACEVERSE は変更せず、回顧テーブル(`review_*`)と生DBから別の特徴表を作る。
すべて「対象日(月)より前の情報だけ」で作る(walk-forward)。設計は reports/raceverse_v3/ を参照。
"""

V3_VERSION = "v3.0"
