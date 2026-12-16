#!/usr/bin/env bash
# 默认新建相邻目录，旧数据、原审核表和试跑输出保持原样。
set -euo pipefail
cd "$(dirname "$0")/.."
py="${ECOSORT_PYTHON:-/root/.virtualenvs/EcoSort/bin/python}"
src="${ECOSORT_SOURCE:-/root/autodl-tmp/EcoSort_Data}"
dir="${ECOSORT_V2:-${src}_v2}"
cfg="$dir/metadata/extended.json"
args=(--root "$dir" --config "$cfg")
draft(){
    "$py" scripts/split_dataset.py "${args[@]}"
    "$py" scripts/validate_splits.py "${args[@]}"
    "$py" scripts/audit_pairs.py "${args[@]}"
}
pages(){
    mkdir -p "$dir/inbox"
    "$py" scripts/group_review.py "${args[@]}"
    "$py" scripts/four_gallery.py "${args[@]}"
}
case "${1:-}" in
    prepare)
        shift
        "$py" scripts/prepare_v2.py --root "$src" --target "$dir" "$@"
        draft
        pages ;;
    auto)
        "$py" scripts/auto_four.py "${args[@]}"
        "$py" scripts/experiment.py --root "$dir" ;;
    pages) pages ;;
    import)
        "$py" scripts/import_review.py "${args[@]}"
        draft ;;
    draft) draft ;;
    seal|freeze-reviewed|freeze-auto)
        test -s "$dir/metadata/auto_four.json" || test -s "$dir/metadata/confirmed.csv" || { echo "缺少已确认的上海四分类标签"; exit 1; }
        "$py" scripts/validate_splits.py "${args[@]}" "--$1" ;;
    train)
        export ECOSORT_DATA="$dir" TASK=four
        bash scripts/run_train.sh "${2:-parallel}" ;;
    *) echo "用法 bash scripts/v2.sh prepare|auto|pages|import|draft|seal|freeze-reviewed|freeze-auto|train";exit 2;;
esac
