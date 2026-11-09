"""全局配置：读取 .env，提供带默认值的强类型配置对象。

维护约定：
- 所有可调参数集中在本文件，业务代码禁止硬编码；
- 所有路径以 BASE_DIR 为基准，保证项目可整体迁移；
- 必填项缺失时由 validate_required() 在启动自检中给出人话提示。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """应用配置（环境变量大小写不敏感，支持 .env）。"""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------------- 应用 ----------------
    app_name: str = "学习助手"
    app_version: str = "0.1.0"
    app_env: str = "dev"

    # ---------------- 大语言模型（百炼 / 兼容 OpenAI 协议） ----------------
    llm_provider: str = "bailian"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "qwen-plus"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048
    llm_timeout: int = 60
    llm_max_retries: int = 2

    # ---------------- 嵌入模型 ----------------
    embedding_provider: str = "bailian"
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-v3"
    embedding_dims: int = 1024
    embedding_batch: int = 10
    embedding_timeout: int = 60

    # ---------------- 存储路径 ----------------
    data_dir: Path = BASE_DIR / "data"
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    md5_registry_path: Path = BASE_DIR / "data" / "md5_registry.json"
    log_dir: Path = BASE_DIR / "logs"
    collection_name: str = "kb_chunks"

    # ---------------- 检索参数 ----------------
    chunk_size: int = 800
    chunk_overlap: int = 150
    recall_k: int = 12
    top_k: int = 5
    score_threshold: float = 0.35
    mmr_lambda: float = 0.5
    use_query_rewrite: bool = False
    use_citation_verify: bool = False
    max_iterations: int = 6

    # ---------------- 日志 ----------------
    log_level_console: str = "INFO"
    log_level_file: str = "DEBUG"
    log_backup_days: int = 365
    log_rotation: str = "midnight"

    # ---------------- 上传限制 ----------------
    max_file_mb: int = 30
    allowed_ext: str = "pdf,txt"

    @model_validator(mode="after")
    def _fill_embedding_key(self) -> "Settings":
        """嵌入模型 Key 留空时复用 LLM 的 Key（百炼同账号同 Key）。"""
        if not self.embedding_api_key:
            self.embedding_api_key = self.llm_api_key
        return self

    # ---------------- 派生属性 ----------------
    @property
    def allowed_extensions(self) -> set[str]:
        return {f".{item.strip().lower().lstrip('.')}" for item in self.allowed_ext.split(",") if item.strip()}

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1024 * 1024

    # ---------------- 行为 ----------------
    def ensure_dirs(self) -> None:
        """确保运行时目录存在（data / uploads / chroma / logs）。"""
        for path in (self.data_dir, self.upload_dir, self.chroma_dir, self.log_dir):
            path.mkdir(parents=True, exist_ok=True)

    def validate_required(self) -> list[str]:
        """返回缺失配置的人话描述；空列表表示配置齐全。"""
        problems: list[str] = []
        if not self.llm_api_key.strip():
            problems.append("缺少 LLM_API_KEY（阿里云百炼 API Key）")
        if not self.embedding_api_key.strip():
            problems.append("缺少 EMBEDDING_API_KEY（留空时会复用 LLM_API_KEY）")
        if self.embedding_dims <= 0:
            problems.append("EMBEDDING_DIMS 必须为正整数")
        if self.chunk_overlap >= self.chunk_size:
            problems.append("CHUNK_OVERLAP 必须小于 CHUNK_SIZE")
        return problems


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings: Settings = get_settings()
