"""业务异常体系统一出口。

设计原则：
1. 业务层只抛 AppError 子类，不抛裸 Exception；
2. 每个异常自带「用户友好文案」，UI 直接展示，不暴露堆栈；
3. 完整堆栈由 logger.exception 记录到文件日志，排障时按 trace_id 定位。
"""

from __future__ import annotations


class AppError(Exception):
    """所有业务异常的基类。"""

    default_user_message = "系统开小差了，请稍后重试。若问题持续，请把日志编号提供给维护者。"

    def __init__(self, message: str = "", *, user_message: str | None = None) -> None:
        super().__init__(message or self.default_user_message)
        self.user_message = user_message or self.default_user_message


class ConfigError(AppError):
    default_user_message = "配置不完整，请检查 .env 文件中的模型密钥与参数。"


class IngestError(AppError):
    default_user_message = "文件入库失败，请检查文件内容后重试。"


class UnsupportedFileError(IngestError):
    default_user_message = "不支持该文件类型，目前仅支持 PDF 和 TXT。"


class EmptyDocumentError(IngestError):
    default_user_message = "未能从文件中提取到有效文本（可能是扫描版 PDF 或空文件）。"


class FileTooLargeError(IngestError):
    default_user_message = "文件超过大小限制。"


class EmbeddingError(AppError):
    default_user_message = "向量化失败，请检查嵌入模型配置或网络后重试。"


class LLMError(AppError):
    default_user_message = "大模型调用失败，请检查模型配置或网络后重试。"


class RetrievalError(AppError):
    default_user_message = "知识库检索失败，请稍后重试。"


class QuizError(AppError):
    default_user_message = "出题或批改失败，请稍后重试。"
