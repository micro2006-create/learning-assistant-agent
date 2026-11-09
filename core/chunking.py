"""中文文本切块。

策略：
- 优先按中文标点/段落切分，避免把一句话拦腰截断；
- chunk_size=800 字符、overlap=150（可在 .env 调整）；
- 保留页码，保证答案引用能定位到原文；
- chunk_id 由 doc_id + 序号派生，重复入库天然幂等。
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.config import settings
from core.models import Chunk
from utils.logger import get_logger
from utils.text import normalize_text

log = get_logger(__name__)

# 中文优先的分隔符：段落 → 句子 → 分句 → 词 → 字符
CHINESE_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""]


def build_splitter(chunk_size: int | None = None, chunk_overlap: int | None = None) -> RecursiveCharacterTextSplitter:
    size = chunk_size or settings.chunk_size
    overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    return RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=CHINESE_SEPARATORS,
        keep_separator=True,
        length_function=len,
    )


def split_text(text: str) -> list[str]:
    """把一段文本切成若干块（已归一化、去空块）。"""
    normalized = normalize_text(text)
    if not normalized:
        return []
    chunks = build_splitter().split_text(normalized)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def split_pages(
    doc_id: str,
    filename: str,
    pages: list[tuple[int | None, str]],
) -> list[Chunk]:
    """把 [(页码, 文本), ...] 切成带页码的 Chunk 列表。"""
    chunks: list[Chunk] = []
    index = 0
    for page_number, raw_text in pages:
        for piece in split_text(raw_text):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}_{index:04d}",
                    doc_id=doc_id,
                    filename=filename,
                    text=piece,
                    page=page_number,
                    chunk_index=index,
                )
            )
            index += 1
    log.debug("切块完成: doc_id=%s chunks=%s", doc_id, len(chunks))
    return chunks
