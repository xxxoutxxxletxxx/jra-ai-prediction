#!/usr/bin/env bash
#
# 最新データで Ranker / RACEVERSE を4馬場で予測し、会場別に統合して公開する。
# 金曜・土曜に実行し、翌日と翌々日のレースを予測する。
#
# 使い方:
#   bash scripts/weekly_raceverse_publish.sh [--dry-run] [--date YYYY-MM-DD] [--days N]
#     --dry-run  予測とサイトデータ生成まで行い、commit / push はしない
#     --date     予測開始日(既定: 明日)
#     --days     予測日数(既定: 2)

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="python3"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p logs
LOG_FILE="logs/weekly_raceverse_$(date +%Y-%m-%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

DRY_RUN=0
DAYS=2
START_DATE="$(date -v+1d +%Y-%m-%d)"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --date) START_DATE="${2:?--date に YYYY-MM-DD が必要です}"; shift 2 ;;
    --days) DAYS="${2:?--days に数値が必要です}"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$DAYS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid --days: $DAYS" >&2; exit 2; }

step() { echo; echo "===================================="; echo "$1"; echo "===================================="; }
fail() { echo "FAILED: $1" >&2; exit 1; }

DB_PATH="data/raw/race.db"
[[ -s "$DB_PATH" ]] || fail "race.db が見つかりません: $DB_PATH"
DB_AGE_HOURS=$(( ( $(date +%s) - $(stat -f %m "$DB_PATH") ) / 3600 ))
echo "予測対象: ${START_DATE} から ${DAYS} 日間"
echo "race.db 最終更新: ${DB_AGE_HOURS} 時間前"
if [[ "$DB_AGE_HOURS" -gt 36 ]]; then
  echo "WARNING: race.db が古いです。先にWindows側 update_race.bat でJRA-VANデータを更新してください。"
fi

step "[1/6] Ranker B0 4馬場予測(2勝クラス以上)"
RANKER_RUN_STARTED="$(date +%s)"
"$PYTHON" -m src.ranker_production_predict --start-date "$START_DATE" --days "$DAYS" \
  --going-scenario all || fail "ranker production predict"
for going in 1 2 3 4; do
  [[ -s "output/predictions_going-${going}.csv" ]] \
    || fail "Ranker going-${going} の予測ファイルがありません(出馬表または入力データを確認): output/predictions_going-${going}.csv"
  [[ "$(stat -f %m "output/predictions_going-${going}.csv")" -ge "$RANKER_RUN_STARTED" ]] \
    || fail "Ranker going-${going} が今回の実行で更新されていません: output/predictions_going-${going}.csv"
done

step "[2/6] RACEVERSE 週次能力指標を最新週まで更新"
FEATURE_CACHE="data/cache/phase5_f_features.parquet"
if [[ ! -s "$FEATURE_CACHE" || "$DB_PATH" -nt "$FEATURE_CACHE" ]]; then
  echo "race.db の更新に合わせて Ranker 特徴量キャッシュを再構築します。"
  "$PYTHON" -m src.build_feature_cache --model F || fail "build_feature_cache --model F"
fi
"$PYTHON" -m raceverse.adapters.existing_ability --weekly --append --end "$(date -v+1d +%Y-%m-%d)" \
  || fail "existing_ability --weekly --append"

step "[3/6] RACEVERSE 学習準備(キャッシュ更新)"
"$PYTHON" -m raceverse.cli --config configs/raceverse_weekly.yaml prepare || fail "raceverse prepare"

step "[4/6] RACEVERSE Formation Bias 4馬場予測"
OUT_DIR="reports/raceverse/predict_${START_DATE//-/}_formation_bias_going_scenarios"
[[ ! -e "$OUT_DIR" ]] || fail "予測成果物が既にあります。上書きしないため中止します: $OUT_DIR"
"$PYTHON" -m raceverse.cli --config configs/raceverse_weekly.yaml predict \
  --date "$START_DATE" --days "$DAYS" --level formation_bias --going-scenarios \
  --production-predictions-template 'output/predictions_going-{going}.csv' --out "$OUT_DIR" \
  || fail "raceverse predict"
ls "$OUT_DIR"/*.json >/dev/null 2>&1 || fail "RACEVERSE予測が生成されていません(出馬表が未登録の可能性): $OUT_DIR"

step "[5/6] 会場別モデルを統合したサイトデータ生成"
RACEVERSE_SITE_JSON="reports/raceverse/site_data_${START_DATE//-/}_formation_bias.json"
"$PYTHON" scripts/build_raceverse_site_data.py --reports-dir "$OUT_DIR" --output "$RACEVERSE_SITE_JSON" \
  || fail "build_raceverse_site_data"
"$PYTHON" scripts/build_unified_site_data.py --raceverse-site-json "$RACEVERSE_SITE_JSON" \
  --overwrite-target-archives \
  || fail "build_unified_site_data"
for f in docs/data/latest.json; do
  [[ -s "$f" ]] || fail "生成物がありません: $f"
done

step "[6/6] 公開(git commit / push)"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "--dry-run のため commit / push はスキップしました。"
  exit 0
fi
git add docs/data/latest.json docs/data/archive/index.json
for ((offset = 0; offset < DAYS; offset++)); do
  archive_date="$(date -j -v+"${offset}"d -f "%Y-%m-%d" "$START_DATE" "+%Y-%m-%d")"
  [[ ! -f "docs/data/archive/${archive_date}.json" ]] || git add "docs/data/archive/${archive_date}.json"
done
if git diff --cached --quiet; then
  echo "公開データに変更がありません。"
else
  git commit -m "Publish unified predictions for ${START_DATE}" \
    -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
fi
git push || fail "git push(ネットワーク/認証を確認して 'git push' を再実行してください)"

echo
echo "SUCCESS: https://xxxoutxxxletxxx.github.io/jra-ai-prediction/"
