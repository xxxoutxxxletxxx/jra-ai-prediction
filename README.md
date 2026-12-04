# 競馬AI予想

これは JRA 中央競馬向けの予測サイトです。機械学習モデルによる予想を参考情報として表示し、GitHub Pages で静的サイトとして公開する構成です。

## 概要

- 競馬予測を行う Python プロジェクトです
- 予測結果は機械学習モデルの参考情報として表示します
- `docs/` 配下の静的ファイルを GitHub Pages で公開します
- 予測対象のローカルデータ (`race.db` など) は GitHub へ含めません

## 安全な公開方針

本リポジトリには、公開に不要な大容量データや機密データを含めない前提です。

- `race.db` は GitHub へ push しません
- JRA-VAN の元データや学習用データはローカルに残すだけにします
- Web 公開に必要なものだけを `docs/` と安全なソースコードに保持します
- `output/` や `data/raw/` の大きな生成物は Git 管理対象外にします

## ローカルでの起動

```bash
python3 -m http.server 8000 --directory docs
```

ブラウザで `http://localhost:8000` を開いて確認してください。

## GitHub Pages での公開

GitHub リポジトリ側で次の設定を行います。

1. GitHub の `Settings` → `Pages` を開く
2. `Build and deployment` → `Deploy from a branch` を選択
3. `Branch` を `main`、`folder` を `/docs` に設定
4. 保存すると `https://<ユーザー名>.github.io/<リポジトリ名>/` で公開されます

### 現行モデルの回収率ページを公開

保存済みの5年Walk-Forward評価データから現行115特徴量 Model B のページを生成し、ダブルクリックで公開する場合は `publish_current_model_b.command` を実行します。予想の再計算は行わず、評価データの単勝回収率が86%を超えていることを確認してから、公開ページと必要なソースだけをコミット・pushします。事前確認だけ行う場合は、ターミナルから `bash scripts/publish_current_model_performance.sh --dry-run` を実行してください。

## 毎週の更新方法

ローカルでは次の手順で予測とサイト更新を行います。

```bash
python3 -m src.ranker_production_predict
python3 scripts/build_site_data.py
```

本番予測は12か月walk-forwardバックテストと同じ特徴量、LightGBM Ranker、
3か月の確率校正、購入判定ルールを使用します。対象日を明示して再実行する場合:

```bash
python3 -m src.ranker_production_predict --start-date 2026-09-12 --days 1
```

ドボン補正の週次予測では、補正前B0と補正後を別々の日時付きCSVに保存し、判定状況と実行時hashを `output/dobon/` に記録します。設定は `configs/dobon_correction.yaml` で固定し、CLIの `--no-correction` でOFF、`--correction` で設定値を強制ONできます。公開前に既存の予測出力を上書きしないよう、`scripts/predict_with_dobon.py` の `--output-prefix` には未使用の名前を指定します。

または、まとめて更新したい場合:

```bash
bash scripts/publish_predictions.sh
```

Macで予測生成からサイト更新・GitHub Pagesへのpushまで一括実行する場合は、プロジェクトフォルダの `競馬AI更新.command`（または `run_all.command`）をダブルクリックします。Mac側の `data/raw/race.db` を使って、直近2日分を予測します。JRA-VANのデータを更新した場合は、更新済みの `race.db` をMac側へコピーしてから実行してください。

このスクリプトは、予測生成 → Web 用 JSON 生成 → `docs/` 更新 → Git への安全なコミットを行う構成です。

> `race.db`、JRA-VAN 元データ、学習用データ、巨大な履歴ファイルは commit 対象に含めません。

RACEVERSEの予測は既存Rankerとは分けて公開します。`raceverse` のレース別JSONを生成した後、次のコマンドでサイト用データを作成します。
```bash
python3 scripts/build_raceverse_site_data.py
```
出力先は `docs/data/raceverse/latest.json` で、掲載ページは `docs/raceverse.html` です。ページにはformation方式の複合条件別成績を掲載し、競馬場タブの選択に合わせて表示を切り替えます。単勝・複勝回収率をクリックすると、年ごとの回収率を確認できます。100%超の回収率は強調表示します。成績データは次のコマンドで `docs/data/raceverse/conditions.json` に生成され、週次公開スクリプトでも更新されます。
未予測件数には、DBにレース情報があっても出馬表が未登録のレースを含めます。条件別成績のクラス欄はレース名・GradeCDに基づく実クラス名（1勝/2勝/3勝クラス、G1/G2/G3など）です。高回収率の条件は確定払戻を使った事後探索の参考値であり、安定した利益を確認した購入ルールではありません。
`週次予想アップロード.command` は、DB更新時にRanker特徴量キャッシュを再構築し、週次能力指標を実行時点まで追記してから予測します。過去バックテストの既定評価期間は変更しません。
```bash
python3 scripts/build_raceverse_conditions_site_data.py
```
開催日別ページでは、開催競馬場ごとにクラス・芝ダート・実距離・馬場の組み合わせ成績を表示します。実距離条件の年別成績を作る場合は `scripts/build_raceverse_yearly_condition_data.py --exact-distance --output <年別CSV>` を実行し、そのCSVを `scripts/build_raceverse_conditions_site_data.py --yearly-input <年別CSV>` に渡します。少数件数の条件は偶然の影響が大きくなります。

公開時は `docs/data/raceverse/` のJSON、対象の開催日別HTML、`docs/raceverse.js`、`docs/raceverse.css` を追加してください。条件別成績は確定払戻による事後集計で、将来の利益を保証しません。

## バックテスト
本番予測や Web サイト生成とは独立して、月次 walk-forward 評価を実行できます。
```bash
python3 -m src.backtest --months 12
```

期間や出力先を指定する場合:

```bash
python3 -m src.backtest --start-month 2025-08 --end-month 2026-08 --out reports/backtest
```

評価月ごとに、その月の月初より前に確定したレースだけで現行の統計ベースモデルを再学習します。結果は `reports/backtest/` に保存され、`predictions.csv` 単体で条件別集計を再現できます。結果着順・払戻などのレース後確定列は特徴量から除外しています。DBのオッズ・人気が最終値の場合、発走前時点を厳密に再現できないため、レポートに注意書きを出します。PNGは `matplotlib` が利用可能な環境で生成されます。

AI予測1位と1番人気が異なる理由は、`predictions.csv` の `historical_wins`、`historical_races`、`historical_win_rate`、`favorite_probability`、`probability_margin_vs_favorite`、`reason_code`、`prediction_reason` で確認できます。現行モデルの判定ルールは、過去勝率（過去勝数 / 過去出走数）が主スコア、過去履歴がない馬は `1 / 出走頭数`、同率の場合は馬番の小さい順です。人気そのものをスコアに加えているわけではありません。

## 本命の買い目ルール

AI予測1位（本命）の単勝購入判定は `src/betting_rules.py` に集約しています。ルールの根拠は12ヶ月 walk-forward バックテスト（2025-09〜2026-08）のオッズ帯別分析（`reports/betting_rule_analysis/summary.md`）です。

- 単勝オッズ 3.0倍未満: モデル予測勝率が 40% 以上の場合のみ購入（「どう見たって勝つ」水準。閾値は 0.30〜0.60 をテストして選定）
- 単勝オッズ 5.0倍〜20.0倍未満: 回収率を見込めるボリューム帯として購入
- 上記以外（3〜5倍・20倍以上・オッズ未取得）: バックテストで回収率が最も低い帯域のため見送り

予測出力では本命馬に `bet_decision`（`BET` / `SKIP`）と `bet_reason` が付き、サイトの推奨馬カードとレース一覧にも表示されます。バックテストレポート（`summary.md` / `summary.json`）の `Rule-Based Betting` 節で同ルールの成績を継続評価できます。

分析の再実行:

```bash
python3 -m src.betting_rule_threshold_analysis
```

なお現状のモデルでは、このルール適用後も単勝ROIは100%に届きません（損失削減のフィルタとして機能）。

## リポジトリ構成

- `docs/`: GitHub Pages 公開用の静的サイト
- `scripts/`: 予測生成と公開用スクリプト
- `src/`: 予測ロジック
- `data/raw/`: ローカルの元データ置き場（`race.db` など、GitHub へは含めない）
- `output/`: ローカル生成物（Git 管理対象外）
- `models/`: 学習済みモデル保存先（必要に応じてローカルのみ）

## 必要な依存関係

```bash
pip install -r requirements.txt
```

## 免責事項

本サイトの予測は参考情報であり、的中や利益を保証するものではありません。予測の精度や表示内容は今後の改善対象ですが、公開用の静的サイト設定と更新フローは安全に維持します。
