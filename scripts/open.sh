#!/usr/bin/env bash
# 独立安装，不覆盖原环境中的 Ultralytics 或 CUDA。
set -euo pipefail
cd "$(dirname "$0")/.."
export ECOSORT_OPEN="${ECOSORT_OPEN:-/root/autodl-tmp/EcoSort_Open}"
py="${ECOSORT_PYTHON:-/root/.virtualenvs/EcoSort/bin/python}"
lib="$ECOSORT_OPEN/lib-8.3.161"
mkdir -p "$lib"
export ECOSORT_WEB_LIB="$lib:${ECOSORT_WEB_LIB:-/root/autodl-tmp/EcoSort_Web/lib}"
export PYTHONPATH="$ECOSORT_WEB_LIB${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_AUTOINSTALL=false
case "${1:-start}" in
  install)
    "$py" -m pip install --no-deps --upgrade --target "$lib" -r requirements-open.txt
    "$py" -c "import clip,streamlit,torch,ultralytics;print(torch.__version__,ultralytics.__version__)"
    ;;
  world) "$py" scripts/open_vocab.py YOLO-World ;;
  yoloe) "$py" scripts/open_vocab.py YOLOE ;;
  start) exec bash scripts/web.sh start ;;
  *) echo "用法 bash scripts/open.sh install|world|yoloe|start"; exit 2 ;;
esac
