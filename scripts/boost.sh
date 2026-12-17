#!/usr/bin/env bash
# 所有增强数据写到新目录。原有分类、检测 v1 与自采目录均保持不变。
set -euo pipefail
cd "$(dirname "$0")/.."
py="${ECOSORT_PYTHON:-/root/.virtualenvs/EcoSort/bin/python}"
root="${ECOSORT_V2:-/root/autodl-tmp/EcoSort_Data_v2}"
work="${ECOSORT_DET:-/root/autodl-tmp/EcoSort_Detection_v2}"
version="${VERSION:-boost_$(date +%Y%m%d_%H%M%S)}"
args=(--root "$root" --work "$work")
mkdir -p "$work/manual" "$work/logs"
case "${1:-help}" in
  sources)
    "$py" -u scripts/boost_sources.py --work "$work" --api edith waste
    exit ;;
  check)
    "$py" -u scripts/experiment.py --root "$root"
    "$py" -c 'import torch,ultralytics;print(torch.__version__,ultralytics.__version__,torch.cuda.get_device_name(0) if torch.cuda.is_available() else "无 CUDA")'
    df -h "$work";exit ;;
  full|local|prepare|train) ;;
  *) echo "用法 bash scripts/boost.sh check|sources|prepare|full|local|train";exit 2;;
esac
exec > >(tee -a "$work/logs/$version.log") 2>&1
echo "增强数据目录 $work  数据版本 $version"
export PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
"$py" - "$root" <<'PY'
import sys,torch,ultralytics
from pathlib import Path
from experiment import splits
data=splits(Path(sys.argv[1]).resolve())
for k,v in data.items():
    n=sum(x["task"]=="detection" for x in v)
    if not n: raise SystemExit("原封存清单未找到检测图片 "+k)
    print(k,"原检测图片",n)
if not torch.cuda.is_available(): raise SystemExit("AutoDL 未检测到 CUDA，请检查开机方式")
print("GPU",torch.cuda.get_device_name(0))
PY
if [[ "$1" != train ]]; then
  if [[ "$1" == full ]]; then
    "$py" -u scripts/boost_sources.py --work "$work" edith waste
  else
    for k in edith waste;do
      if [[ -e "$work/manual/$k.zip" || -d "$work/sources/$k" ]];then
        "$py" -u scripts/boost_sources.py --work "$work" "$k"
      fi
    done
  fi
  lib="$work/annotation_lib"
  if ! PYTHONPATH="$lib:$PYTHONPATH" "$py" -c 'import transformers;from transformers import SamModel;assert transformers.__version__=="4.44.2"' >/dev/null 2>&1;then
    "$py" -m pip install --no-deps --upgrade --target "$lib" -r requirements-annotate.txt
  fi
  if [[ "${TACO:-1}" == 1 ]];then
    "$py" -u scripts/boost_sources.py --work "$work" taco &
    downloader=$!
    trap 'kill "$downloader" 2>/dev/null || true' EXIT
  fi
  params=(--per-label "${PER_LABEL:-100}" --skip-supplement)
  if [[ -n "${MODEL_DIR:-}" ]];then params+=(--models "$MODEL_DIR");fi
  export HF_HOME="${HF_HOME:-$work/hf_cache}" HF_HUB_DOWNLOAD_TIMEOUT=120
  PYTHONPATH="$lib:$PYTHONPATH" "$py" -u scripts/auto_boxes.py "${args[@]}" "${params[@]}"
  if [[ -n "${downloader:-}" ]];then wait "$downloader";trap - EXIT;fi
  if [[ "$1" == prepare ]];then echo "准备完成，待补充来源到位后运行 full";exit;fi
  "$py" -u scripts/detection_data.py "${args[@]}" --version "$version"
elif [[ -z "${VERSION:-}" ]];then
  echo "请用 VERSION=已有数据版本 bash scripts/boost.sh train";exit 2
fi
"$py" -u scripts/yolo_expanded.py train "${args[@]}" --version "$version" --epochs "${EPOCHS:-50}" --batch "${BATCH:-4}" --workers 2 --device 0 --weights "${WEIGHTS:-yolo11n.pt}"
