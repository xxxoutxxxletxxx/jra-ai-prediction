# 回顧基盤 特徴量定義(review_v1)

すべての列は `data/cache/review/review_base.db`(既存 `race.db` とは別ファイル)の新規テーブルに保存される。
符号は **正 = 速い/強い**。単位は秒、m/s、または無次元(z)。欠損は `NULL`(0で埋めない)。
「情報時点」は、その値を計算するのに使ったデータの範囲。**事後** = 当該レースの結果を使う(予想特徴に直接使えない)、
**事前** = 対象日より前の情報だけ。

## 共通ルール

| 項目 | 定義 |
|---|---|
| 基準時計・基準ラップ・位置予測 | 対象レースが属する月の月初より前のデータだけで学習(月次walk-forward)。`first_figure_month`(既定2016-01)より前は学習期間のため指数はNULL |
| 完全同条件 | 同じ競馬場・芝/ダ・距離・TrackCD(内外回り)。異距離・異コースの勝ち時計は秒のまま比較しない |
| クラス | `JyokenInfoJyokenCD4`/`GradeCD` から newcomer<maiden<class1<class2<class3<open<listed<g3<g2<g1。順序は比較候補の列挙にだけ使い、G1/G2/G3の優劣は断定しない |
| 不確実性 | 馬場差・基準時計に由来する秒単位の不確実性を `*_unc*` / `speed_figure_uncertainty` として保持 |

## review_race_features(レース単位・事後)

### ラップ形状(先頭馬の区間ラップ。全馬の個別ラップではない)

区間 `i` の距離 `L_i`(先頭区間は端数 `Kyori mod 200`、以降200m)、ラップ `t_i`。速度 `v_i = L_i / t_i`。
基準 `mu_i, sigma_i` は同コース(場・芝ダ・距離・TrackCD)×区間の過去実績を、(芝ダ×距離)へ `n/(n+20)` で縮小。`sigma` 下限 0.10 m/s。

| 列 | 定義 | 備考 |
|---|---|---|
| `section_z_json` | `z_i = (v_i - mu_i) / max(sigma_i, 0.10)` | 正 = その区間が基準より速い |
| `early_pace_z` | 区間中点が 600m 未満の区間の `z` を距離加重平均 | 先行争いの激しさではなく先頭の序盤速度 |
| `middle_pace_z` | 序盤・終盤を除く区間の `z` 加重平均 | 1200m以下は中盤が無くNULL |
| `late_pace_z` | 区間中点がゴール手前 600m 以内の区間の `z` 加重平均 | |
| `mid_relaxation_mps` | 序盤平均速度 − 中盤平均速度 | 正 = 中盤で減速 |
| `late_reacceleration_mps` | 終盤平均速度 − 中盤平均速度 | 正 = 終盤で再加速 |
| `late_deceleration_mps` | 終盤区間の前半平均速度 − 後半平均速度 | 正 = 終盤に失速 |
| `long_spurt_m` | ゴール側から遡り `z > 0` が連続する距離 | 閾値 0 は暫定(検証で選択する項目) |
| `pace_variability` | `z` の標準偏差 | コース固有差は `z` 化で除去済み |
| `pace_anomaly_score` | `z` の二乗平均平方根(対角共分散のMahalanobis距離) | 区間間相関は未考慮の初期版 |
| `front_pack_congestion` | 最初に使える角の通過順位原文で、先頭5頭の隣接間隔のうち順序尺度≦1の割合 | 順序尺度のみ(下記)。信頼度は `front_pack_gap_n`/`front_pack_corner` |
| `lap_quality` | `ok` / `reference_sparse`(基準の標本<30) | |
| `data_quality` | `ok` / `check`(ラップ合計−勝ち時計の絶対値>1秒など) / `no_reference` | |

通過順位の間隔記号(`(`,`)`,`,`,`-`,`=`): JRA-VANでの馬身対応はリポジトリ内で確認できていないため、馬身には換算しない。
順序尺度 0=カッコ内で横並び / 1=`,`または記号なし / 2=`-` / 3=`=` だけを保持(間隔が単調に広がることのみを前提)。
`corner_gap_min_lengths` / `corner_gap_max_lengths` は常にNULL。

### 時計の基準と馬場差

| 列 | 定義 | 情報時点 |
|---|---|---|
| `ref_time_class_s` `T_ref(cond,class)` | 勝ち時計 `log` の Ridge(説明変数: コース・クラス・年齢条件・距離項。馬場状態は入れない)の予測を `exp` | 対象月より前 |
| `ref_time_anchor_s` `T_ref(cond,anchor)` | 同じコースを共通アンカー(class1・3歳以上)に置いた予測 | 同上 |
| `track_variant_review_s` | 同日・同場・同芝ダの**他レース**の勝ち時計残差(`log`)の中央値を `n/(n+2)` で0へ縮小し、`T_ref(cond,class)` で秒換算(正 = 時計が掛かる) | 事後(対象レース除外 leave-one-race-out) |
| `track_variant_review_unc_s` / `_n` | `max(1.4826·MAD, 0.004)/√n` を秒換算 / 参照レース数 | |
| `track_variant_pre_s` | 発走前に確定した情報だけ: 同日で発走時刻が先のレース(重み1)+直近の過去開催日(10日以内, 重み0.5)の重み付き中央値(縮小あり) | 事前 |
| `track_variant_time_s` | 日内の馬場状態変化による加算分: `T_ref(cond,class) × expm1(c_surface × (自レースの馬場状態コード − 同日の他レースの平均))`(正 = 時計が掛かる)。回顧用馬場差へ足して使う。`c_surface` は同日内の勝ち時計残差(log)を同日内の馬場状態コード差へ回帰した係数(芝ダ別・月次walk-forward、標本1,500レース未満・|t|<2 の月は未推定でNULL)。他レースが無い日・馬場状態が同日で一定の日は0/NULL。時刻の線形傾きは検証で悪化したため不採用 | 事後(同日の馬場状態コードを使うため) |
| `sigma_time_s` | 馬場差除去後の勝ち時計残差の標準偏差(surface×距離帯, 過去のみ)×`T_ref` | 対象月より前 |

### 時計水準(仕様4.3-E)

| 列 | 定義 |
|---|---|
| `race_winner_absolute_speed` | 勝ち馬の `absolute_speed_figure` |
| `race_top3_absolute_speed_mean` / `race_top5_absolute_speed_median` | 着順上位3頭の平均 / 5頭の中央値。頭数不足はNULL |
| `race_field_absolute_speed_{mean,std,iqr}` | 時計のある全馬の分布(std は3頭以上、iqr は4頭以上) |
| `race_level_vs_class` | 勝ち馬の `relative_to_class_figure / sigma_time_s`(同条件・同クラスの過去水準に対するz) |
| `race_top3_vs_class_z` | 上位3頭のクラス内指数平均 / `sigma_time_s` |
| `race_level_above_class_probability` | 未校正のため常にNULL |
| `race_time_reliability` | `1/(1+馬場差不確実性/0.3s) × min(1,参照数/4) × 1/(1+0.25·max(0,異常度−1.5)) ×(基準品質が低いと0.7)` |

### 同開催・上位クラス比較の集計

`upper_class_comparison_count`, `beat_higher_class_time_count`, `beat_higher_class_time_rate`(実測の勝ち時計で上位クラスを上回った件数と割合)、
`best_upper_class_gap_s`(最大)/`median_upper_class_gap_s`、同じ指標の補正後版(`*_adjusted_*`)。
`direct_*` は A0/A1(同日・同一週末かつコース区分一致)だけの集計。最も都合のよい1件だけを採らず、全比較をペア表に保存している。
近似距離(A3)は上の列に混ぜず、別列 `approx_distance_comparison_count`, `approx_distance_beat_adjusted_count`,
`approx_distance_best_adjusted_gap_s`, `approx_distance_median_adjusted_gap_s`(補正後の差だけ。実測差は定義しない)で持つ。

## review_race_time_comparisons(ペア・事後)

対象 = 下位クラスのレース、比較先 = 同一開催内・完全同条件・より上位クラスのレース。

| 列 | 定義 |
|---|---|
| `condition_match_level` / `comparison_scope` | A0 `same_day`(同日・コース区分一致) / A1 `same_weekend`(同一開催で2日以内・区分一致) / A2 `same_meeting`(同一開催内) / A3 `approx_distance`(同一開催・同じ芝ダで距離差が1〜400m。下記) |
| `raw_gap_s` | `T_raw(比較先の勝ち) − T_raw(対象の勝ち)`(観測事実。正 = 対象が速い) |
| `adjusted_gap_s` | `T_norm(比較先) − T_norm(対象)`、`T_norm = T_raw − variant_s`。馬場差は**2レースとも除いた**その日の残差から推定 |
| `variant_target_s` / `variant_comparison_s` / `variant_uncertainty_s` | 各側の馬場差(秒)と合成不確実性 |
| `beat_higher_class_time` | `raw_gap_s > 0`(観測事実)。`_adjusted` は補正後。「強い」という判断は別の推定値 |
| `comparison_quality` | `{A0:1.0,A1:0.8,A2:0.6} × 1/(1+不確実性/0.3s) ×(コース区分不一致で0.8) / (1+0.02×日差)` |
| `provenance_json` | コース区分一致、馬場差の参照数、年齢条件、上級戦が重賞か、両レースの序盤/終盤ペースz・中盤緩和、馬場コード |

### A3 近似距離

距離が違う2レースは秒のまま比較できないため、比較先の補正済み時計を、同コースの基準時計(アンカー)の比で対象の距離へ換算する:
`adjusted_gap_s = (T_raw(比較先) − variant_比較先) × T_ref(対象cond,anchor) / T_ref(比較先cond,anchor) − (T_raw(対象) − variant_対象)`(正 = 対象が速い)。
`raw_gap_s` と `beat_higher_class_time` は NULL(異距離の実測の時計差は定義できない)。`beat_higher_class_time_adjusted` だけが出る。
`comparison_quality` は A0-A2 の式の `A3=0.5` に `1/(1+距離差/400)` を掛けて下げる。距離でラップ配分(序盤・終盤)が変わる影響は換算に入っていないため、
`provenance_json` に距離・距離差・内外回り一致・換算方法を残す。既存の `upper_class_*` / `direct_*` 集計には含めない。

手計算の例(仕様4.3-F、テスト `SpecExampleTest`): 土曜1勝 1:58.6、日曜3勝 1:59.0、日曜は0.2秒速い馬場(`variant=-0.2`)
→ `raw_gap = +0.40`、`adjusted_gap = (119.0+0.2) − 118.6 = +0.60`。

## 斤量補正(`weight_adjustment.py`)

係数 `b`(基準時計に対する割合/kg。負 = 重いほど遅い)は、同一馬の連続2走(間隔70日以内、指数差±6秒以内)で `Δ(指数/T_ref(anchor))` を `Δ斤量` へ回帰した原点通りの傾き。
馬の固定効果が差分で消えるため「強い馬ほど重い斤量」の交絡を受けない。対象月の月初より前に終わったペアだけで月次推定し、ペア数5,000未満・`b ≥ 0` の月は未推定。
補正量 `weight_adjustment_s = −b × (W − 55kg) × T_ref(cond,anchor)`(標準斤量55kgへの換算)。推定値は約 −0.0005/kg(100秒のレースで約0.05秒/kg)で、補正量の標準偏差は約0.1秒(指数のばらつき約1.4秒に比べ小さい)。

## review_horse_race_features(馬×レース・事後)

| 列 | 定義 |
|---|---|
| `raw_time_seconds` | `Time`(MSST)を秒へ |
| `adjusted_time_seconds` | `raw_time − track_variant_review_s` |
| `raw_speed_advantage_s` | `T_ref(cond,class) − raw_time` |
| `normalized_speed_advantage_s` = `relative_to_class_figure` | `T_ref(cond,class) − adjusted_time`(クラス内水準との差) |
| `absolute_speed_figure` = `performance_seconds` | `T_ref(cond,anchor) − adjusted_time`(クラス横断の絶対水準。大きいほど強い) |
| `absolute_speed_figure_pre` | 同上だが馬場差に予測用 `track_variant_pre_s` を使用(発走前情報のみ) |
| `speed_z` | `normalized_speed_advantage_s / sigma_time_s` |
| `weight_carried_kg` / `weight_adjustment_s` / `absolute_speed_figure_w55` | 斤量補正(下記)。`absolute_speed_figure_w55 = absolute_speed_figure + weight_adjustment_s`(係数が未推定の間は補正なし = 元の指数。`weight_adjustment_s` はNULL)。元の `absolute_speed_figure` は変更しない |
| `speed_figure_uncertainty` | `√(馬場差不確実性² + (sigma_time_s/√n_cell)²)`(n_cell = 同コース・クラス・年齢条件の過去レース数) |
| `first_corner_relative_position` / `last_corner_relative_position` | `(rank−1)/(N−1)`(0=先頭, 1=最後方)。最初/最後に有効なコーナー |
| `position_gain` | `first − last`(正 = 前進)。2コーナー以上ある場合のみ |
| `position_variability` / `front_quartile_corner_share` | 各コーナー相対位置の標準偏差 / 相対位置≦0.25のコーナー割合 |
| `position_vs_gate_residual` | 初角位置と、枠・頭数・距離・馬場・騎手の過去平均・コースから予測した位置(Ridge, 月次walk-forward)との差(正 = 予測より後ろ) |
| `last_corner_gap_ahead_level` | 最終コーナー原文での1つ前方との間隔の順序尺度 |
| `position_data_quality` | 有効コーナー数: 3以上 `ok` / 1-2 `partial` / 0 `none` |
| `last3f_sec` | 上がり3F(`HaronTimeL3`) |
| `late_speed_seconds` | `ref_last3f − (last3f − variant_last3f)`。`ref_last3f` は後3Fの同様のRidge基準、馬場差は時計と同率。前半の流れは補正していない(低信頼) |
| `late_speed_vs_field_s` | 同レース出走馬の上がり3F中央値 − 当該馬(同一レース内比較。ペースを共有するため頑健) |
| `incident_count` / `incident_types_json` | 不利DB未接続のためNULL(0にしない) |
| `incident_adjusted` | 常に0(不利補正なし) |
| `estimated_external_loss_seconds` / `estimated_external_advantage_seconds` / `loss_std_seconds` | 未校正のためNULL |
| `review_adjusted_performance` | `performance_seconds + loss − advantage`。損失がNULLのため現状は `performance_seconds` と同値 |
| `performance_uncertainty` | `speed_figure_uncertainty` |

## review_horse_pre_race_profiles / review_horse_profile_snapshots(事前)

| 列 | 定義 |
|---|---|
| `base_ability_seconds` | `n_eff/(n_eff+k)·観測 + k/(n_eff+k)·事前`。観測 = `performance_seconds`(−8〜+6にclip)の `0.5^(日数/半減期)` 加重平均、`n_eff = (Σw)²/Σw²`、事前 = その時点の年齢別(2〜6歳以上)の過去全馬平均。既定 `k=1`、半減期90日 |
| `base_uncertainty_seconds` | `std(年齢別の過去全馬)/√(n_eff+k)` |
| `observed_skill_seconds` | 縮小前の加重平均 |
| `early_position_ability` | `position_vs_gate_residual` の同様の縮小平均(負 = 予測より前に行く) |
| `late_speed_ability` | `late_speed_vs_field_s` の同様の縮小平均 |
| `effective_race_count` / `prior_races` | `n_eff` / 使った過去走数 |
| `supporting_race_ids_json` | 重みの大きい根拠レース(最大5) |
| 適性5軸(`early_pace_tolerance` ほか) | 期待超過 `y = clip(指数) − 直前時点の base_ability` の、母集団の傾き(月次)を除いた馬別の反応を、今走のレース特徴(標準化)へ回帰した縮小推定 `Σ w x u/(Σ w x² + K)`。0 = 平均的/履歴なし。軸・特徴・K・半減期は下記 |
| `distance_aptitude_json` | 距離区分(sprint ≤1300 / mile ≤1700 / middle ≤2100 / long)別の期待超過の縮小平均 `Σ w y/(Σ w + 10)`(半減期365日)。履歴のある区分だけ `{"区分": {"aptitude": 値, "n": 重み付き件数}}` |
| `going_aptitude_json` | 同様に {turf,dirt}×{firm(良), wet(稍重以上)} 別 |

適性5軸の対応(正 = そのレース形状で期待を超える。K・半減期は2019-2021で選び2022年以降で再確認):

| 軸 | レース特徴 x | K / 半減期(日) |
|---|---|---|
| `early_pace_tolerance` | `early_pace_z` | 30 / 730 |
| `late_acceleration_affinity` | `late_reacceleration_mps` | 100 / 730 |
| `long_spurt_affinity` | `long_spurt_m` | 100 / 180 |
| `deceleration_resistance` | `late_deceleration_mps`(終盤失速レースで崩れない) | 100 / 730 |
| `pace_change_affinity` | `pace_variability` | 300 / 730 |

説明力は小さい: 2022年以降の期待超過の二乗誤差の改善率は `early_pace_tolerance` 約0.26%、`deceleration_resistance` 約0.13%、他は約0.01%(`docs/review_model_validation.md` 10章)。
個々の馬のペース反応はこのデータからほとんど推定できないため、強く縮小している。距離・馬場適性の方が説明力がある(同10章)。

使うのは `date < 対象日` の走だけ(同日の別走も使わない)。`review_horse_pre_race_profiles` は走ごと(その走の直前時点)、
`review_horse_profile_snapshots` は `as_of_date` 時点(既定は最終開催翌日)。

## 予想側へ渡す事前特徴(`raceverse/review/features.py`)

`rv_*` 列。直前走の回顧結果(`shift`)と上記プロファイルのみ。対象レース自身の `review_race_features` /
`review_horse_race_features` は結合しない。
`rv_last{1,2,3}_abs_fig`, `rv_best3_abs_fig`, `rv_mean3_abs_fig`(直近3走の絶対時計指数), `rv_last1_rel_fig`, `rv_last1_speed_z`,
`rv_last1_race_level_z`, `rv_last1_race_top3_abs`, `rv_last1_direct_beat`(直前走が同開催で上位クラスの勝ち時計を実測で上回ったか),
`rv_last1_direct_best_adj_gap`, `rv_last1_late_vs_field`, `rv_last1_position_gain`, `rv_last1_{early,late}_pace_z`, `rv_last1_speed_unc`,
`rv_base_ability`, `rv_base_uncertainty`, `rv_effective_races`, `rv_observed_skill`, `rv_early_position_ability`, `rv_late_speed_ability`。

### v2(斤量補正・適性。`features.V2_COLUMNS`)

| 列 | 定義 |
|---|---|
| `rv_last1_abs_fig_w55` / `rv_mean3_abs_fig_w55` | 直前走 / 直近3走平均の斤量補正済み指数(±clip) |
| `rv_base_ability_w55` | 斤量補正済み指数から作った基礎能力(`review_horse_pre_race_profiles.base_ability_w55_seconds`。元の `base_ability_seconds` とは別列) |
| `rv_last1_weight_adj` | 直前走の斤量補正量(秒) |
| `rv_weight_adj_today` | 今走の負担重量と、過去だけで推定した係数による換算量(秒)。負担重量は出馬表で確定、結果には依存しない |
| `rv_dist_apt` / `rv_dist_apt_n` | 今走の距離区分の距離適性と、その根拠の重み付き件数。履歴の無い区分は0 / 0 |
| `rv_going_apt` / `rv_going_apt_n` | 今走の馬場グループ({芝,ダ}×{良,稍重以上})の馬場適性と件数。**馬場状態コードは当日のもの**(前日時点は予報しか分からない。`_nogoing` 版で影響を確認) |
| `rv_apt_early_pace` ほか4軸 | 適性5軸(馬単位の値。今走のレース形状は使わない) |

## 馬の能力データベース(`review_horse_ability_db`, `horse_db.py`)

馬1頭=1行。`as_of_date` より前の走だけから作る(同日・以降の走は使わない)。`python -m raceverse.review build` の `snapshot_as_of`(既定: 最終開催翌日)の時点が入る。
主な列: `base_ability_w55_seconds`(斤量補正の基礎能力。主に使う)、`base_ability_seconds`(補正なし)、`base_uncertainty_seconds`、`profile_confidence`(n_eff/(n_eff+k))、
`ability_percentile`(as_of前365日以内に出走し3走以上の馬の分布の中での位置。0-100)、`recent_form_delta`(直近3走の補正指数平均 − 基礎能力)、
`best_figure_w55` / `last_figure_w55` / `mean3_figure_w55`、`early_position_ability` / `late_speed_ability`、適性5軸、`distance_aptitude_json` / `going_aptitude_json`、
`best_distance_band` / `best_going_group`(履歴のある区分で適性値が最大のもの)、`recent_runs_json`(直近5走)、`n_runs` / `n_runs_365d` / `is_active` / `last_race_date`。
走数が少ない馬は縮小で平均へ寄る(`profile_confidence` が低い)。順位の目安にはなるが、確信度とセットで読む。
