#!/usr/bin/env bash
# 默认加载仓库权重，显式指定的外部实验目录优先。
set -euo pipefail
cd "$(dirname "$0")"
export ECOSORT_PYTHON="${ECOSORT_PYTHON:-$(command -v python)}"
if [[ -d artifacts/cls/runs ]]; then
  if [[ -f artifacts/models.json && ( -z "${ECOSORT_DATA:-}" || -z "${ECOSORT_DET:-}" ) ]]; then
    "$ECOSORT_PYTHON" scripts/restore_models.py
  fi
  export ECOSORT_DATA="${ECOSORT_DATA:-$PWD/artifacts/cls}"
  export ECOSORT_DET="${ECOSORT_DET:-$PWD/artifacts/det}"
fi
case "${1:-local}" in
  local) exec bash scripts/web.sh start ;;
  cloud) exec bash scripts/deepseek.sh ;;
  review) exec bash scripts/open.sh review ;;
  *) echo "用法 bash launch.sh [local|cloud|review]" >&2; exit 2 ;;
esac
