"""配置加载：参数放 config/*.yml，密钥放 .env，全项目唯一入口。"""

import os

import yaml
from dotenv import load_dotenv

from utils.path_tool import get_abs_path

# 先加载 .env（已存在的环境变量优先，不会被覆盖）
load_dotenv(get_abs_path(".env"))


def _load_yaml(relative_path: str) -> dict:
    with open(get_abs_path(relative_path), "r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


rag_conf = _load_yaml("config/rag.yml")
chroma_conf = _load_yaml("config/chroma.yml")
agent_conf = _load_yaml("config/agent.yml")
prompts_conf = _load_yaml("config/prompts.yml")

def _read_secret(name: str) -> str:
    """读取密钥：环境变量优先；其次读取 Streamlit secrets（云端部署用）。

    Streamlit Community Cloud 不会读取仓库里的 .env，而是把 Secrets 注入
    st.secrets；本地运行时没有该文件，异常时回退为空字符串即可。
    """
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        import streamlit as st

        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


LLM_API_KEY = _read_secret("LLM_API_KEY")
EMBEDDING_API_KEY = _read_secret("EMBEDDING_API_KEY")
