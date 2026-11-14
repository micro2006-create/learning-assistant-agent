"""模型工厂：切换对话模型 / 嵌入模型的唯一入口。

维护约定：
- 业务代码只调用 chat_model / embed_model，不直接 import 具体模型类；
- 换厂商只改 config/rag.yml（provider / base_url / model），密钥放 .env；
- 默认：对话 = DeepSeek 官方 deepseek-flash；嵌入 = 本地 BGE（fastembed，不需要 Key）。
"""

import os
from abc import ABC, abstractmethod

from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from utils.config_handler import EMBEDDING_API_KEY, LLM_API_KEY, rag_conf
from utils.logger_handler import logger
from utils.path_tool import get_abs_path

# 对话模型预设（OpenAI 兼容端点），base_url 留空时使用这里的内置值
CHAT_PRESETS = {
    "deepseek": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-flash"},
    "qianwen": {"base_url": "https://maas.qianwenaiapi.com/compatible-mode/v1", "model": "qwen3.8-flash"},
    "bailian": {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-plus"},
    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "custom": {},
}

# 远程嵌入模型预设（embedding_provider 不是 local 时才使用）
EMBEDDING_PRESETS = {
    "qianwen": {
        "base_url": "https://maas.qianwenaiapi.com/compatible-mode/v1",
        "model": "qwen3.7-text-embedding",
        "dims": 1024,
    },
    "bailian": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "text-embedding-v3",
        "dims": 1024,
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "text-embedding-3-small",
        "dims": 1536,
    },
    "custom": {},
}


class BaseModelFactory(ABC):
    @abstractmethod
    def generator(self):
        """生成模型实例。"""


class LocalEmbeddings(Embeddings):
    """本地嵌入模型（fastembed + BGE 中文模型）：离线、免费、不需要任何 Key。"""

    def __init__(self, model_name: str, cache_dir: str):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            # HuggingFace 直连不可用时自动走镜像；xet 传输后端在部分 Windows 环境下会报权限错误，禁用
            os.environ.setdefault("HF_ENDPOINT", str(rag_conf.get("hf_endpoint", "https://hf-mirror.com")))
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            from fastembed import TextEmbedding

            os.makedirs(self.cache_dir, exist_ok=True)
            logger.info("[嵌入模型]加载本地模型 %s（首次运行需下载，约 95MB）", self.model_name)
            self._model = TextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._ensure_model().embed(list(texts))
        return [list(map(float, vector)) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = next(iter(self._ensure_model().query_embed([text])))
        return list(map(float, vector))


class ChatModelFactory(BaseModelFactory):
    def generator(self, extra_body: dict | None = None) -> ChatOpenAI:
        provider = str(rag_conf.get("chat_provider", "deepseek"))
        if provider not in CHAT_PRESETS:
            raise ValueError(f"未知的 chat_provider：{provider}，可选 {list(CHAT_PRESETS)}")
        preset = CHAT_PRESETS[provider]
        base_url = str(rag_conf.get("chat_base_url") or preset.get("base_url", ""))
        model = str(rag_conf.get("chat_model_name") or preset.get("model", ""))
        if not LLM_API_KEY:
            raise RuntimeError("缺少 LLM_API_KEY：请把 .env.example 复制为 .env 并填入 DeepSeek API Key")
        logger.info("[模型]对话模型: provider=%s model=%s", provider, model)
        return ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=LLM_API_KEY,
            temperature=float(rag_conf.get("chat_temperature", 0)),
            timeout=int(rag_conf.get("chat_timeout", 120)),
            max_retries=2,
            extra_body=extra_body,
            # 流式场景也回传 usage，供模型台账统计 token 消耗
            stream_usage=True,
        )


class EmbeddingsFactory(BaseModelFactory):
    def generator(self) -> Embeddings:
        provider = str(rag_conf.get("embedding_provider", "local"))
        if provider == "local":
            return LocalEmbeddings(
                model_name=str(rag_conf.get("embedding_model_name", "BAAI/bge-small-zh-v1.5")),
                cache_dir=get_abs_path(str(rag_conf.get("embedding_cache_dir", "data/models"))),
            )
        if provider not in EMBEDDING_PRESETS:
            raise ValueError(f"未知的 embedding_provider：{provider}，可选 local 或 {list(EMBEDDING_PRESETS)}")
        preset = EMBEDDING_PRESETS[provider]
        base_url = str(rag_conf.get("embedding_base_url") or preset.get("base_url", ""))
        model = str(rag_conf.get("embedding_model_name") or preset.get("model", ""))
        if not EMBEDDING_API_KEY:
            raise RuntimeError(f"embedding_provider={provider} 需要 EMBEDDING_API_KEY，请在 .env 中配置")
        logger.info("[模型]嵌入模型: provider=%s model=%s", provider, model)
        return OpenAIEmbeddings(
            model=model,
            base_url=base_url,
            api_key=EMBEDDING_API_KEY,
            dimensions=int(rag_conf.get("embedding_dims", preset.get("dims", 1024))),
            chunk_size=int(rag_conf.get("embedding_batch", 32)),
            check_embedding_ctx_length=False,
            timeout=int(rag_conf.get("chat_timeout", 120)),
            max_retries=2,
        )


chat_model = ChatModelFactory().generator()
# 结构化输出（出题）需要关闭 DeepSeek 思考模式：思考模式不支持强制 tool_choice
structured_chat_model = ChatModelFactory().generator(extra_body={"thinking": {"type": "disabled"}})
embed_model = EmbeddingsFactory().generator()
