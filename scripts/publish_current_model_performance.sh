#!/usr/bin/env bash
#
# 保存済みの現行Model B評価データをサイトへ掲載し、GitHub Pagesへ公開する。
#
# 使い方:
#   bash scripts/publish_current_model_performance.sh [--dry-run]

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="python3"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
elif [[ $# -gt 0 ]]; then
  echo "使い方: $0 [--dry-run]" >&2
  exit 2
fi

fail() {
  echo "エラー: $1" >&2
  exit 1
}

git rev-parse --show-toplevel >/dev/null 2>&1 || fail "Gitリポジトリではありません。"
git remote get-url origin >/dev/null 2>&1 || fail "GitHub remote origin が設定されていません。"
git diff --cached --quiet || fail "既にステージ済みの変更があります。先に個別にコミットしてください。"
UPSTREAM="$(git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null)" \
  || fail "現在のブランチにpush先のupstreamが設定されていません。"
UNPUBLISHED_COMMITS="$(git rev-list --count "${UPSTREAM}..HEAD")"
[[ "$UNPUBLISHED_COMMITS" -eq 0 ]] \
  || fail "push前のローカルコミットが${UNPUBLISHED_COMMITS}件あります。先に個別に公開してください。"

mkdir -p logs
LOG_FILE="logs/publish_model_b_$(date +%Y-%m-%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "[1/4] 保存済みの評価データからサイトページを生成"
"$PYTHON" scripts/build_current_model_performance_page.py
PAGE="docs/current-model-performance.html"
[[ -s "$PAGE" ]] || fail "サイトページが生成されていません: $PAGE"
grep -q "単勝回収率 86\\." "$PAGE" || fail "単勝回収率86%超の表示を確認できません。"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "--dry-run: commit / push は行いません。"
  git status --short -- "$PAGE" README.md docs/index.html scripts/build_current_model_performance_page.py \
    scripts/publish_current_model_performance.sh publish_current_model_b.command
  exit 0
fi

echo "[2/4] 公開対象だけをステージ"
git add -- \
  README.md \
  docs/index.html \
  docs/current-model-performance.html \
  scripts/build_current_model_performance_page.py \
  scripts/publish_current_model_performance.sh \
  publish_current_model_b.command

STAGED_FILES="$(git diff --cached --name-only)"
while IFS= read -r file; do
  case "$file" in
    README.md|docs/index.html|docs/current-model-performance.html|\
    scripts/build_current_model_performance_page.py|\
    scripts/publish_current_model_performance.sh|publish_current_model_b.command)
      ;;
    *) fail "許可されていないファイルがステージされています: $file" ;;
  esac
done <<< "$STAGED_FILES"

if git diff --cached --quiet; then
  echo "公開対象に変更がありません。"
  exit 0
fi

echo "[3/4] 公開データをコミット"
git commit -m "Publish current Model B performance page" \
  -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"

echo "[4/4] GitHub Pagesへpush"
git push || fail "git push に失敗しました。認証・ネットワークを確認して再実行してください。"

echo "公開しました: https://xxxoutxxxletxxx.github.io/jra-ai-prediction/current-model-performance.html"
