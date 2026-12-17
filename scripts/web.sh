#!/usr/bin/env bash
# 在项目之外安装网页依赖，保持正在运行的训练环境不变。
set -euo pipefail
cd "$(dirname "$0")/.."
py="${ECOSORT_PYTHON:-/root/.virtualenvs/EcoSort/bin/python}"
lib="${ECOSORT_WEB_LIB:-/root/autodl-tmp/EcoSort_Web/lib}"
export PYTHONPATH="$lib${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-start}" in
  install)
    "$py" -m pip install --target "$lib" -r requirements-web.txt
    "$py" -c "import streamlit, torch, torchvision, ultralytics; print(streamlit.__version__, torch.__version__)"
    ;;
  start)
    # 通过 --target 安装时，Streamlit 可能误判为开发模式，导致指定端口失败。
    # AutoDL 多进程共享 inotify 配额；不监听源码，更新代码后重启即可。
    exec "$py" -m streamlit run scripts/app.py --global.developmentMode=false --server.fileWatcherType=none --server.address "${ECOSORT_HOST:-127.0.0.1}" --server.port "${ECOSORT_PORT:-8501}" --server.maxUploadSize 12 --server.headless true
    ;;
  *) echo '用法 bash scripts/web.sh install 或 bash scripts/web.sh start'; exit 2;;
esac
