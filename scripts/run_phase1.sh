#!/usr/bin/env bash
# 默认只处理外部目录中已经下载的来源。下载来源需要明确指定。
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${ECOSORT_PYTHON:-/root/.virtualenvs/EcoSort/bin/python}"
"$PYTHON" -V
"$PYTHON" -m unittest discover -s tests -v
for source in "$@"; do
    "$PYTHON" scripts/download.py "$source"
done
"$PYTHON" scripts/inspect_dataset.py
"$PYTHON" scripts/clean_dataset.py --distance 6 --workers 4
"$PYTHON" scripts/split_dataset.py --seed 42 --ratios 0.6 0.2 0.2
"$PYTHON" scripts/validate_splits.py
"$PYTHON" scripts/review.py
echo '已生成待审草案。测试集禁止用于调参、选模或阈值设置。'
