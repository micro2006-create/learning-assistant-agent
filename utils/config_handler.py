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

LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "").strip()
