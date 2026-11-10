"""模型工厂：切换 LLM / 嵌入模型的唯一入口。

维护约定：
- 业务代码只允许调用 get_llm() / get_embeddings()，禁止直接 import 具体模型类；
- 换模型只改本文件的预设表 + .env 的 Key/模型名；
- 千问AI平台（platform.qianwenai.com）与阿里云百炼是两套服务，端点不同：
  * 千问AI平台：https://maas.qianwenaiapi.com/compatible-mode/v1（sk-ws- 按量付费 Key）
  * 阿里云百炼：https://dashscope.aliyuncs.com/compatible-mode/v1
- 嵌入模型维度必须与向量库一致，通过 embedding_fingerprint() 校验。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from core.config import settings
from utils.exceptions import ConfigError
from utils.logger import get_logger

log = get_logger(__name__)

# 阿里云百炼（DashScope）OpenAI 兼容端点
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 千问AI平台 OpenAI 兼容端点（与百炼不是同一服务，Key 不可混用）
QIANWEN_BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"

# LLM 预设：base_url + 默认模型名，Key 统一来自 .env
LLM_PRESETS: dict[str, dict[str, Any]] = {
    "qianwen": {"base_url": QIANWEN_BASE_URL, "model": "qwen3.8-flash"},
    "bailian": {"base_url": DASHSCOPE_BASE_URL, "model": "qwen-plus"},
    # DeepSeek 官方 API：可用模型 deepseek-v4-pro / deepseek-flash（无 embedding 服务）
    "deepseek": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-v4-pro"},
    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "custom": {},
}

# 嵌入模型预设：text-embedding-v3 固定 1024 维，单批最多 10 条
EMBEDDING_PRESETS: dict[str, dict[str, Any]] = {
    "qianwen": {"base_url": QIANWEN_BASE_URL, "model": "qwen3.7-text-embedding", "dims": 1024},
    "bailian": {"base_url": DASHSCOPE_BASE_URL, "model": "text-embedding-v3", "dims": 1024},
    "openai": {"base_url": "https://api.openai.com/v1", "model": "text-embedding-3-small", "dims": 1536},
    "custom": {},
}


def _resolve_llm() -> dict[str, Any]:
    if settings.llm_provider not in LLM_PRESETS:
        raise ConfigError(
            f"未知的 LLM_PROVIDER: {settings.llm_provider}",
            user_message=f"LLM_PROVIDER 配置有误：{settings.llm_provider}，可选 {list(LLM_PRESETS)}",
        )
    preset = LLM_PRESETS[settings.llm_provider]
    base_url = settings.llm_base_url or preset.get("base_url", "")
    model = settings.llm_model or preset.get("model", "")
    if not settings.llm_api_key:
        raise ConfigError("LLM_API_KEY 为空", user_message="缺少 LLM_API_KEY，请在 .env 中配置百炼 API Key。")
    if not base_url or not model:
        raise ConfigError("LLM 的 base_url 或 model 为空", user_message="LLM 配置不完整，请检查 base_url 与模型名。")
    return {"base_url": base_url, "model": model, "api_key": settings.llm_api_key}


def _resolve_embedding() -> dict[str, Any]:
    if settings.embedding_provider not in EMBEDDING_PRESETS:
        raise ConfigError(
            f"未知的 EMBEDDING_PROVIDER: {settings.embedding_provider}",
            user_message=f"EMBEDDING_PROVIDER 配置有误：{settings.embedding_provider}，可选 {list(EMBEDDING_PRESETS)}",
        )
    preset = EMBEDDING_PRESETS[settings.embedding_provider]
    base_url = settings.embedding_base_url or preset.get("base_url", "")
    model = settings.embedding_model or preset.get("model", "")
    if not settings.embedding_api_key:
        raise ConfigError(
            "EMBEDDING_API_KEY 为空", user_message="缺少 EMBEDDING_API_KEY，请在 .env 中配置（可复用 LLM_API_KEY）。"
        )
    if not base_url or not model:
        raise ConfigError("嵌入模型的 base_url 或 model 为空", user_message="嵌入模型配置不完整，请检查 base_url 与模型名。")
    return {"base_url": base_url, "model": model, "api_key": settings.embedding_api_key}


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """获取对话模型单例（temperature=0，降低随机性）。"""
    cfg = _resolve_llm()
    log.debug("初始化 LLM: provider=%s model=%s", settings.llm_provider, cfg["model"])
    return ChatOpenAI(
        model=cfg["model"],
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
        max_retries=settings.llm_max_retries,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    """获取嵌入模型单例。

    注意：check_embedding_ctx_length=False，否则 langchain 会先用 tiktoken
    把文本转成 token 数组，百炼兼容端点不接受这种入参。
    """
    cfg = _resolve_embedding()
    log.debug(
        "初始化嵌入模型: provider=%s model=%s dims=%s batch=%s",
        settings.embedding_provider,
        cfg["model"],
        settings.embedding_dims,
        settings.embedding_batch,
    )
    return OpenAIEmbeddings(
        model=cfg["model"],
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        dimensions=settings.embedding_dims,
        chunk_size=settings.embedding_batch,
        check_embedding_ctx_length=False,
        timeout=settings.embedding_timeout,
        max_retries=settings.llm_max_retries,
    )


# 语义化别名，读代码更直观
get_embedding = get_embeddings


def embedding_fingerprint() -> str:
    """嵌入模型指纹，写入/校验向量库元数据，换模型时必须重建。"""
    return f"{settings.embedding_provider}:{settings.embedding_model}:{settings.embedding_dims}"


def clear_factory_cache() -> None:
    """清空模型单例缓存（测试与切换配置时使用）。"""
    get_llm.cache_clear()
    get_embeddings.cache_clear()


def ping_llm() -> str:
    """连通性自检：调用一次对话模型，返回模型回复。"""
    llm = get_llm()
    reply = llm.invoke("请只回复两个字：正常")
    content = getattr(reply, "content", str(reply))
    return str(content).strip()


def ping_embedding() -> int:
    """连通性自检：调用一次嵌入模型，返回向量维度。"""
    vector = get_embeddings().embed_query("连通性测试")
    return len(vector)
