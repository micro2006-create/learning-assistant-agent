#!/usr/bin/env bash
# 一键启动（macOS / Linux）
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [ ! -d ".venv" ]; then
  echo "首次运行：创建虚拟环境并安装依赖…"
  python3 -m venv .venv
  ./.venv/bin/python -m pip install --upgrade pip
  ./.venv/bin/python -m pip install -r requirements.txt
  echo "依赖安装完成。请复制 .env.example 为 .env 并填写 LLM_API_KEY 后重新运行。"
  exit 0
fi

if [ ! -f ".env" ]; then
  echo "缺少 .env 文件，请复制 .env.example 为 .env 并填写 LLM_API_KEY。"
  exit 1
fi

./.venv/bin/python -m streamlit run app/streamlit_app.py
