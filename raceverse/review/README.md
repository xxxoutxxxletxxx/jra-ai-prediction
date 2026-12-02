# raceverse.review — 全レース回顧基盤(新base)

現行 Ranker / RACEVERSE(base・formation・pace)とは**独立した別実装**。`data/raw/race.db` は読み取り専用(`mode=ro`)で、
出力は別ファイル `data/cache/review/review_base.db` の新規テーブルだけ。仕様: `RACEVERSE_Review_Base_Implementation.md`。

```bash
python -m raceverse.review audit                    # docs/review_data_audit.md を生成(Phase 0)
python -m raceverse.review build                    # 全レースの回顧テーブルを構築(約2分)
python -m raceverse.review report 2026-1018-08-04-07-11        # レース回顧(数値根拠つき)
python -m raceverse.review horse 2026-1018-08-04-07-11 <KettoNum>   # 馬の回顧JSON
python -m raceverse.review horse-db top --limit 30          # 馬の能力データベース: 現役の基礎能力(斤量補正)上位
python -m raceverse.review horse-db search ドウデュース     # 馬名(部分一致)/horse_idで検索
python -m raceverse.review horse-db card <KettoNum>        # 1頭の能力カード(JSON)
python -m raceverse.review horse-db export                 # data/output/horse_ability_db.csv へ出力
python scripts/review_validation.py --grid          # docs/review_model_validation.md とケーススタディ
python scripts/review_phase4_ablation.py            # 現行Rankerに回顧特徴を足した同条件walk-forward比較
python -m unittest discover -s tests -p "test_review_*.py"
```

| モジュール | 役割 |
|---|---|
| `adapters.py` / `classes.py` | 既存アダプタに発走時刻・クラス辞書・コーナー原文を足す |
| `stats.py` | `past_only_moments`(対象月より前だけの集計)・階層縮小・重み付き中央値 |
| `lap_reference.py` / `race_analyzer.py` | 基準ラップ(過去のみ・階層縮小)とレースのラップ形状 |
| `speed_figure.py` | 基準時計(Ridge)・馬場差(回顧用 leave-one-race-out / 予測用)・全馬の時計指数・レース水準 |
| `race_time_comparison.py` | 同日・同一週末・同一開催の完全同条件(A0-A2)と、距離差400m以内の近似距離(A3)で上位クラスの勝ち時計と比較 |
| `weight_adjustment.py` | 斤量補正: 同一馬の連続2走の一階差分で月次walk-forward推定した係数。標準斤量55kgへ換算した `absolute_speed_figure_w55`(元の指数は変更しない) |
| `intraday_variant.py` | 日内の馬場変化: 同日内の馬場状態コード差による加算分 `track_variant_time_s`(係数は芝ダ別・月次walk-forward) |
| `aptitude.py` | 適性5軸・距離適性・馬場適性(期待超過の縮小推定。強い縮小で、説明力は小さい) |
| `position_analyzer.py` | コーナー相対位置・馬群間隔記号(順序尺度)・枠からの位置残差 |
| `incident_normalizer.py` | 不利レコードの正規化(ソース未接続の間は NULL) |
| `performance.py` | 上がり3F・補正済みパフォーマンスの組み立て |
| `profile_model.py` | 基礎能力(縮小推定)・時点別スナップショット |
| `features.py` | 予想側へ渡す事前特徴 `rv_*`(直前走の回顧のみ)。v1=`PRE_RACE_COLUMNS`、v2(斤量補正・適性)=`V2_COLUMNS`、全部=`ALL_COLUMNS` |
| `live_features.py` | 本番予測用: 出馬表(結果なし)つきで回顧を一括構築し、`PRODUCTION_COLUMNS` を作る。`python -m src.ranker_production_predict`(モデルBの既定。回顧特徴を含む) |
| `horse_db.py` | 馬の能力データベース `review_horse_ability_db`(馬1頭=1行、as_of時点)と検索・上位・カード |
| `store.py` / `pipeline.py` / `report.py` / `validation.py` / `audit.py` | 保存・構築・レポート・リーク検査・監査 |

定義は `docs/review_feature_definitions.md`、データ監査は `docs/review_data_audit.md`、検証は `docs/review_model_validation.md`。

## 守っていること

- 基準時計・基準ラップ・位置予測は対象月の月初より前のデータだけ(`tests/test_review_speed_and_comparison.py::FutureInvarianceTest` が未来を書き換えても過去の出力が不変であることを検査)。
- 馬場差は対象レースを除いて推定(回顧用)。発走前に確定した情報だけの予測用を別列で保持。
- 予想特徴は対象日より前の走だけ。対象レース自身の回顧は結合しない。
- 不利DBは存在しないため不利は NULL(0にしない)。不利の固定秒数補正はしない。
- 斤量係数・日内馬場係数・適性の母集団統計は対象月の月初より前だけで推定し、標本不足・符号不正の月は未推定(NaN)。適性は `date <` 対象日の走だけ。
- 旧版で作ったDBでも `build` で列が自動追加される(`store.connect` の ALTER)。

## 未実装(次工程)

- 不利DBの接続と不利損失の学習(ソース未入手)
- 馬群間隔記号の馬身換算(JRA-VANでの記号の定義がリポジトリ内・手元資料で確認できていない。確認できるまで順序尺度のまま)
- 本番Rankerへの接続(2026-11-25に、2勝クラス以上のモデルBとして既定で接続済み。それ以前は `--review-features` の実験的・既定OFFだった。ablationでは Winner Logloss が 2.1828→2.1487 に改善したが、ROIの改善は確認できていない)
