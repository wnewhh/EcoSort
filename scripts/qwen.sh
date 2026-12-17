#!/usr/bin/env bash
# Python 3.8 网页与 Python 3.11 推理分开运行，均不改动训练权重。
set -euo pipefail
cd "$(dirname "$0")/.."
export ECOSORT_QWEN="${ECOSORT_QWEN:-/root/autodl-tmp/EcoSort_Qwen}"
home="$ECOSORT_QWEN"
web="${ECOSORT_PYTHON:-/root/.virtualenvs/EcoSort/bin/python}"
py="$home/venv/bin/python"
export UV_PYTHON_INSTALL_DIR="$home/python"
export UV_CACHE_DIR="$home/cache"
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$home"
unset PYTHONPATH
valid_python(){
  # 仅有 bin/python 并不能证明上次 Conda 事务已经完成。
  [[ -x "$py" ]] &&
    "$py" -I -c 'import sys, ssl, zlib, ctypes, pip; assert sys.version_info[:2] == (3,11)' &&
    "$py" -I -m pip --version
}

preserve_partial(){
  # 保留中断的环境，不触碰 model、原训练环境和 Conda 全局缓存。
  if [[ -e "$home/venv" || -L "$home/venv" ]]; then
    local backup
    backup="$(mktemp -d "$home/incomplete.XXXXXXXX")"
    mv "$home/venv" "$backup/venv"
    echo "已保留上次未完成的环境 $backup/venv"
  fi
}

prepare_python(){
  export CONDA_PKGS_DIRS="$home/conda-pkgs"
  export TMPDIR="$home/tmp"
  mkdir -p "$CONDA_PKGS_DIRS" "$TMPDIR"
  if valid_python; then
    echo "复用已有 Qwen 环境"
    return
  fi
  preserve_partial
  if command -v python3.11 >/dev/null; then
    if python3.11 -m venv "$home/venv" && valid_python; then return; fi
    preserve_partial
  fi
  if command -v conda >/dev/null; then
    echo "使用独立 Conda 缓存 $CONDA_PKGS_DIRS"
    if conda create --copy -y -p "$home/venv" python=3.11 pip && valid_python; then return; fi
    echo "Conda 创建失败，改用独立 uv 安装 Python 3.11"
    preserve_partial
  fi
  if [[ ! -x "$home/tools/bin/uv" ]]; then
    "$web" -m pip install --no-cache-dir --target "$home/tools" uv==0.7.13
  fi
  "$home/tools/bin/uv" venv --seed --python 3.11 "$home/venv"
  valid_python || { echo "Python 3.11 或 pip 不完整，请查看上方安装日志"; exit 1; }
}

install_qwen(){
  prepare_python
  "$py" -I -m pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url "${QWEN_TORCH_INDEX:-https://download.pytorch.org/whl/cu118}"
  "$py" -I -m pip install --no-cache-dir -r requirements-qwen.txt
  "$py" -I -c 'import torch, torchvision; from transformers import Qwen2_5_VLForConditionalGeneration; assert torch.cuda.is_available(), "请检查 GPU 和驱动"; print(torch.cuda.get_device_name(0))'
}
download_qwen(){
  # 使用独立进程锁，避免重复启动损坏临时文件。
  flock -n "$home/download.lock" "$web" scripts/qwen_download.py "$home/model"
}
check_qwen(){
  "$py" -I scripts/qwen_worker.py "$home/model" --smoke
}
start_qwen(){
  [[ -x "$py" && -s "$home/model/model-00005-of-00005.safetensors" ]] || { echo "请先运行 bash scripts/qwen.sh deploy"; exit 1; }
  export ECOSORT_DEVICE="${ECOSORT_DEVICE:-cuda:0}"
  exec 9>&-
  exec bash scripts/open.sh review
}
# 避免两个安装任务同时移动或写入环境。
case "${1:-deploy}" in
  env|install|deploy)
    exec 9>"$home/install.lock"
    flock -n 9 || { echo "已有 Qwen 部署任务运行，请勿重复启动"; exit 1; } ;;
esac
case "${1:-deploy}" in
  env) prepare_python ;;
  deploy) install_qwen; download_qwen; check_qwen; start_qwen ;;
  install) install_qwen ;;
  download) download_qwen ;;
  check) check_qwen ;;
  start) start_qwen ;;
  *) echo '用法 bash scripts/qwen.sh deploy|env|install|download|check|start'; exit 2 ;;
esac
