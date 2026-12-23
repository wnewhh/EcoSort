#!/usr/bin/env bash
# 优先加载随附权重。GitHub 克隆版沿用 AutoDL 数据盘路径。
set -euo pipefail
cd "$(dirname "$0")"
export ECOSORT_PYTHON="${ECOSORT_PYTHON:-$(command -v python)}"
if [[ -d artifacts/cls/runs ]]; then
  export ECOSORT_DATA="${ECOSORT_DATA:-$PWD/artifacts/cls}"
  export ECOSORT_DET="${ECOSORT_DET:-$PWD/artifacts/det}"
fi
case "${1:-local}" in
  local) exec bash scripts/web.sh start ;;
  cloud) exec bash scripts/deepseek.sh ;;
  review) exec bash scripts/open.sh review ;;
  *) echo "用法 bash launch.sh [local|cloud|review]" >&2; exit 2 ;;
esac
