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
# 避免两个进程同时安装依赖、发布数据或占用同一张卡。
case "${1:-help}" in
  sources|deps|models|boxes|full|local|prepare|train)
    exec 9>>"$work/.boost.lock"
    flock -n 9 || { echo "增强任务正在运行，请勿重复启动"; exit 75; }
    ;;
esac

# 使用和实际标注相同的导入路径，拒绝残缺的命名空间包。
check_annotation_lib() {
  PYTHONPATH="$1:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}" "$py" - "$1" <<'CHECK'
import sys
from pathlib import Path
import transformers as t
expected = Path(sys.argv[1]).resolve() / "transformers/__init__.py"
if not t.__file__ or Path(t.__file__).resolve() != expected or t.__version__ != "4.44.2":
    raise SystemExit("标注依赖不完整或版本冲突 " + str(t.__file__))
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor
print("自动标注依赖检查通过", t.__version__, t.__file__)
CHECK
}

# 安装到独立临时目录，验证通过后再切换，保留旧环境用于诊断。
lib="$work/annotation_lib"
ensure_annotation_lib() {
  local stage
  if [[ -d "$lib" ]] && check_annotation_lib "$lib"; then return 0; fi
  stage=$(mktemp -d "$work/.annotation-XXXXXXXX")
  echo "正在独立安装标注依赖 $stage"
  "$py" -m pip install --no-deps --target "$stage" -r requirements-annotate.txt
  check_annotation_lib "$stage"
  if [[ -e "$lib" || -L "$lib" ]]; then mv -T "$lib" "$stage.previous"; fi
  mv -T "$stage" "$lib"
  check_annotation_lib "$lib"
}

case "${1:-help}" in
  models) "$py" -u scripts/teacher_files.py "${MODEL_DIR:-$work/teachers}"; exit ;;
  deps) ensure_annotation_lib; exit ;;
  sources)
    "$py" -u scripts/boost_sources.py --work "$work" --api edith waste
    exit ;;
  check)
    "$py" -u scripts/experiment.py --root "$root"
    "$py" -c 'import torch,ultralytics;print(torch.__version__,ultralytics.__version__,torch.cuda.get_device_name(0) if torch.cuda.is_available() else "无 CUDA")'
    df -h "$work";exit ;;
  boxes|full|local|prepare|train) ;;
  *) echo "用法 bash scripts/boost.sh check|deps|models|boxes|sources|prepare|full|local|train";exit 2;;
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
if [[ "$1" == boxes ]]; then
  echo "只使用现成检测框，跳过教师模型和自动标注"
  "$py" -u scripts/boost_sources.py --work "$work" edith waste
  "$py" -u scripts/detection_data.py "${args[@]}" --version "$version" --no-pseudo
elif [[ "$1" != train ]]; then
  if [[ "$1" == full ]]; then
    "$py" -u scripts/boost_sources.py --work "$work" edith waste
  else
    for k in edith waste;do
      if [[ -e "$work/manual/$k.zip" || -d "$work/sources/$k" ]];then
        "$py" -u scripts/boost_sources.py --work "$work" "$k"
      fi
    done
  fi
  ensure_annotation_lib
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
