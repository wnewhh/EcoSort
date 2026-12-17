#!/usr/bin/env bash
# 在当前终端隐藏输入，密钥仅传给网页进程，不写入配置。
set +x
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  read -r -s -p "粘贴 DeepSeek 官方 API Key（输入不可见），按回车确认：" DEEPSEEK_API_KEY
  printf '\n'
fi
[[ -n "$DEEPSEEK_API_KEY" ]] || { echo "未输入密钥"; exit 1; }
export DEEPSEEK_API_KEY
export ECOSORT_DEVICE="${ECOSORT_DEVICE:-cuda:0}"
export ECOSORT_HOST=127.0.0.1
unset ECOSORT_QWEN ECOSORT_SEMANTIC
# 已有 CLIP 时保留本地复核，不触发任何模型下载。
if [[ -s "${ECOSORT_OPEN:-/root/autodl-tmp/EcoSort_Open}/ViT-B-32.pt" ]]; then
  export ECOSORT_SEMANTIC=1
fi
exec bash scripts/open.sh start
