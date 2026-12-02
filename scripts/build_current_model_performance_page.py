#!/usr/bin/env python3
"""Build the public performance page from the verified Model B metrics."""

from __future__ import annotations

import html
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "ranker_model_b_5y_202109_202609_exact115"
    / "metrics.json"
)
OUTPUT_PATH = PROJECT_ROOT / "docs" / "current-model-performance.html"


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    result = metrics["current_model_b"]
    feature_count = int(metrics["feature_count"])
    races = int(result["races"])
    win_roi_pct = float(result["win_roi_pct"])
    hit_rate_pct = float(result["win_hit_rate_pct"])
    investment_yen = int(result["win_investment_yen"])
    return_yen = int(result["win_return_yen"])
    evaluation_start = html.escape(str(metrics["evaluation_start"]))
    evaluation_end = html.escape(str(metrics["evaluation_end_exclusive"]))

    if feature_count != 115:
        raise ValueError(f"Expected the current 115-feature Model B, got {feature_count}")
    if races <= 0 or win_roi_pct <= 86.0:
        raise ValueError(
            f"Model B must have races and win ROI above 86%; got {races} races, "
            f"{win_roi_pct:.2f}%"
        )
    if investment_yen <= 0 or return_yen < 0:
        raise ValueError("Invalid investment or return values in Model B metrics")

    page = f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>現行モデルの回収率 | 競馬AI予想</title>
  <link rel="stylesheet" href="style.css">
  <style>
    .performance-card {{ max-width: 760px; margin: 2rem auto; padding: 1.5rem; }}
    .performance-card table {{ width: 100%; border-collapse: collapse; }}
    .performance-card th, .performance-card td {{ padding: .75rem; border-bottom: 1px solid #ddd; text-align: left; }}
    .performance-roi {{ font-size: 2rem; font-weight: 700; }}
    .performance-note {{ line-height: 1.7; }}
  </style>
</head>
<body>
<div class="page">
  <header class="site-header">
    <h1>現行モデルの回収率</h1>
    <p class="sub">現行115特徴量 Model B・5年間の週次Walk-Forward評価</p>
    <a class="archive-link" href="index.html">&lsaquo; 予想サイトへ戻る</a>
  </header>
  <main>
    <section class="performance-card">
      <p class="performance-roi">単勝回収率 {win_roi_pct:.2f}%</p>
      <table>
        <tbody>
          <tr><th>評価期間</th><td>{evaluation_start}〜{evaluation_end}（終了日は含まず）</td></tr>
          <tr><th>対象</th><td>2勝クラス以上の平地競走（1着賞金800万円超）</td></tr>
          <tr><th>レース数</th><td>{races:,}レース</td></tr>
          <tr><th>単勝的中率</th><td>{hit_rate_pct:.2f}%</td></tr>
          <tr><th>投資額</th><td>{investment_yen:,}円（各レースTop1に100円）</td></tr>
          <tr><th>確定払戻</th><td>{return_yen:,}円</td></tr>
          <tr><th>特徴量数</th><td>{feature_count}</td></tr>
        </tbody>
      </table>
      <p class="performance-note">
        各週の予測は、その週より前に確定したデータで学習し、直近3か月の勝率校正を行った検証結果です。
        払戻にはレース後に確定した払戻を使っています。発走前オッズを用いた運用成績ではなく、
        将来の的中や利益を保証するものでも、購入を推奨するものでもありません。
      </p>
    </section>
  </main>
  <footer class="site-footer">
    <p>過去の評価結果は将来の成績を示すものではありません。</p>
  </footer>
</div>
</body>
</html>
"""
    OUTPUT_PATH.write_text(page, encoding="utf-8")
    print(f"Generated {OUTPUT_PATH}")
    print(f"Model B: {races:,} races, win ROI {win_roi_pct:.2f}%")


if __name__ == "__main__":
    main()
