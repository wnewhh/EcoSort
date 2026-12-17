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
install_qwen(){
  # 复用本机 Python 3.11 或 conda，缺少时由 uv 安装独立解释器。
  if [[ ! -x "$py" ]]; then
    if command -v python3.11 >/dev/null && python3.11 -m venv "$home/venv"; then
      echo "已创建 Python 3.11 环境"
    elif command -v conda >/dev/null; then
      conda create -y -p "$home/venv" python=3.11 pip
    else
      "$web" -m pip install --target "$home/tools" uv==0.7.13
      "$home/tools/bin/uv" venv --seed --python 3.11 "$home/venv"
    fi
  fi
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
  exec bash scripts/open.sh review
}
case "${1:-deploy}" in
  deploy) install_qwen; download_qwen; check_qwen; start_qwen ;;
  install) install_qwen ;;
  download) download_qwen ;;
  check) check_qwen ;;
  start) start_qwen ;;
  *) echo '用法 bash scripts/qwen.sh deploy|install|download|check|start'; exit 2 ;;
esac
