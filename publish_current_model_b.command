#!/bin/bash
cd "$(dirname "$0")"
bash scripts/publish_current_model_performance.sh "$@"
status=$?
echo
if [ "$status" -eq 0 ]; then
  echo "処理が完了しました。"
else
  echo "エラーで終了しました(コード $status)。logs/ を確認してください。"
fi
read -n 1 -s -r -p "何かキーを押すと閉じます..."
exit "$status"
