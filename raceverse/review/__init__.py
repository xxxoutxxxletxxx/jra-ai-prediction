"""RACEVERSE 回顧基盤(新base)。現行Ranker/RACEVERSEとは独立した別モジュール。

観測事実(時計・通過順位・不利記述)と推定値(馬場差・基準時計・補正時計)を分離し、
すべての基準値は「対象月より前のデータだけ」で作る(walk-forward)。仕様は
RACEVERSE_Review_Base_Implementation.md、定義は docs/review_feature_definitions.md を参照。
"""

FEATURE_VERSION = "review_v1"
