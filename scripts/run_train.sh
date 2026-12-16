#!/usr/bin/env bash
# 一个终端启动两种任务。分类模型依次训练，检测可并行。
set -euo pipefail
cd "$(dirname "$0")/.."
py="${ECOSORT_PYTHON:-/root/.virtualenvs/EcoSort/bin/python}"
mode="${1:-serial}"
if (( $# )); then shift; fi
cls=("$py" -u scripts/train_cls.py --task "${TASK:-fine}" --batch "${CLS_BATCH:-16}" --workers 2 "$@")
det=("$py" -u scripts/train_det.py --batch "${DET_BATCH:-4}" --workers 2 "$@")
case "$mode" in
  cls) "${cls[@]}" ;;
  det) "${det[@]}" ;;
  serial) "${cls[@]}"; "${det[@]}" ;;
  parallel)
    "${cls[@]}" & c=$!
    "${det[@]}" & d=$!
    trap 'kill "$c" "$d" 2>/dev/null || true; exit 130' INT TERM
    status=0
    wait "$c" || status=1
    wait "$d" || status=1
    exit "$status" ;;
  *) echo "用法 bash scripts/run_train.sh cls|det|parallel|serial [--pilot]" >&2;exit 2 ;;
esac
