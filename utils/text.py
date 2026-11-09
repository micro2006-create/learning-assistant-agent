"""文本归一化工具。

所有入库文本与日志文本都经此处理，保证：
- 编码统一为 UTF-8 字符串（解码在 file_io 完成）；
- 换行统一为 \\n；
- 去掉零宽字符、BOM、控制字符，避免切块与检索出现脏字符。
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

# 零宽字符与 BOM
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\ufeff"), None)

# 允许保留的空白：普通空格与换行
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE = re.compile(r"[ \t\u3000]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """归一化文本：统一换行、去不可见字符、压缩空白。"""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_INVISIBLE)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    # 去掉每行首尾空白
    text = "\n".join(line.strip() for line in text.split("\n"))
    return text.strip()


def clean_filename(filename: str) -> str:
    """只保留文件名，防止路径穿越（../ 等）。"""
    return Path(filename).name.strip() or "未命名文件"


def preview_text(text: str, limit: int = 120) -> str:
    """截取预览片段，用于日志与 UI 展示。"""
    text = normalize_text(text).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"


def format_size(num_bytes: int) -> str:
    """字节数转可读大小。"""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"
