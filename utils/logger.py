"""日志体系：控制台精简 + 文件完整 + 长期保存。

- 控制台：只输出必要信息（默认 INFO），短格式，方便观察运行状态；
- 文件：DEBUG 全量，带 时间/级别/模块/文件:函数:行号/trace_id/进程号，完整堆栈；
- 轮转：按天切分，默认保留 365 天（配置 0 表示永久保留）；
- error.log：仅 ERROR 及以上，排障先看它。

用法：
    from utils.logger import setup_logging, get_logger, set_trace_id
    setup_logging()                # 入口处调用一次（幂等）
    log = get_logger(__name__)
    log.info("...")
"""

from __future__ import annotations

import logging
import sys
from contextvars import ContextVar
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any

LOGGER_NAME = "learning_assistant"

_TRACE_ID: ContextVar[str] = ContextVar("trace_id", default="-")

CONSOLE_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
FILE_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(funcName)s:%(lineno)d "
    "| pid=%(process)d | trace=%(trace_id)s | %(message)s"
)

# 第三方库日志过多，统一降噪，不向控制台/根日志传播
_NOISY_LOGGERS = ("httpx", "httpcore", "urllib3", "openai", "chromadb", "langchain", "langgraph")


class _TraceFilter(logging.Filter):
    """把当前请求的 trace_id 注入每条日志。"""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        record.trace_id = _TRACE_ID.get()
        return True


def set_trace_id(trace_id: str | None) -> None:
    """设置当前请求的追踪 ID，用于串联一次提问/上传的全部日志。"""
    _TRACE_ID.set(trace_id or "-")


def get_trace_id() -> str:
    return _TRACE_ID.get()


def _reconfigure_stdout_utf8() -> None:
    """Windows 控制台默认 GBK，重配为 UTF-8，避免中文日志乱码。"""
    stream = sys.stdout
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is None:
        return
    try:
        reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # pragma: no cover - 极少失败，失败保持原样
        pass


def _build_file_handler(
    path: Path,
    level: int,
    fmt: logging.Formatter,
    rotation: str,
    backup_days: int,
) -> TimedRotatingFileHandler:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = TimedRotatingFileHandler(
        filename=str(path),
        when=rotation,
        interval=1,
        backupCount=backup_days,  # 0 = 不删除历史日志
        encoding="utf-8",
        delay=True,
    )
    handler.suffix = "%Y-%m-%d"
    handler.setLevel(level)
    handler.setFormatter(fmt)
    return handler


def setup_logging(settings: Any = None, *, force: bool = False) -> logging.Logger:
    """初始化日志（幂等，可被 Streamlit 反复调用）。"""
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers and not force:
        return logger

    if settings is None:
        from core.config import settings as app_settings

        settings = app_settings

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    level_console = getattr(logging, str(settings.log_level_console).upper(), logging.INFO)
    level_file = getattr(logging, str(settings.log_level_file).upper(), logging.DEBUG)
    backup_days = max(0, int(settings.log_backup_days))
    rotation = str(settings.log_rotation or "midnight")
    log_dir = Path(settings.log_dir)

    _reconfigure_stdout_utf8()

    formatter_file = logging.Formatter(FILE_FORMAT, "%Y-%m-%d %H:%M:%S")
    trace_filter = _TraceFilter()

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level_console)
    console.setFormatter(logging.Formatter(CONSOLE_FORMAT, "%H:%M:%S"))
    console.addFilter(trace_filter)

    app_file = _build_file_handler(log_dir / "app.log", level_file, formatter_file, rotation, backup_days)
    app_file.addFilter(trace_filter)

    error_file = _build_file_handler(log_dir / "error.log", logging.ERROR, formatter_file, rotation, backup_days)
    error_file.addFilter(trace_filter)

    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(console)
    logger.addHandler(app_file)
    logger.addHandler(error_file)

    for name in _NOISY_LOGGERS:
        noisy = logging.getLogger(name)
        noisy.setLevel(logging.WARNING)
        noisy.propagate = False

    logger.debug("日志系统初始化完成: 控制台=%s 文件=%s 目录=%s", level_console, level_file, log_dir)
    return logger


def get_logger(name: str) -> logging.Logger:
    """获取带命名空间的 logger，例如 get_logger(__name__)。"""
    return logging.getLogger(f"{LOGGER_NAME}.{name}")
