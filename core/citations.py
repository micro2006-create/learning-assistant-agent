"""引用处理：解析 [S1] 编号、校验合法性、生成来源卡片。

防幻觉策略：
- 答案中出现的引用编号必须来自本轮检索结果，否则视为伪造引用；
- 全部引用非法时，上层应拒答；
- 部分非法时，移除非法编号并在答案末尾提示用户谨慎参考。
"""

from __future__ import annotations

import re

from core.models import Citation, RetrievedChunk
from utils.logger import get_logger

log = get_logger(__name__)

CITATION_PATTERN = re.compile(r"\[(S\d+)\]")


def extract_labels(answer_text: str) -> set[str]:
    """提取答案中出现的全部引用编号。"""
    return {match.group(1) for match in CITATION_PATTERN.finditer(answer_text or "")}


def validate_citations(answer: str, chunks: list[RetrievedChunk]) -> tuple[str, set[str], set[str]]:
    """校验引用编号。

    Returns:
        (清理后的答案, 有效编号集合, 非法编号集合)
    """
    valid = {chunk.label for chunk in chunks if chunk.label}
    used = extract_labels(answer)
    invalid = used - valid
    cleaned = answer
    if invalid:
        log.warning("发现非法引用编号: %s，已从答案中移除", sorted(invalid))
        for label in invalid:
            cleaned = cleaned.replace(f"[{label}]", "")
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned, used & valid, invalid


def build_citations(chunks: list[RetrievedChunk], used_labels: set[str]) -> list[Citation]:
    """按引用编号生成来源卡片（保持引用出现顺序）。"""
    if not used_labels:
        return []
    citations: list[Citation] = []
    for chunk in chunks:
        if chunk.label and chunk.label in used_labels:
            citations.append(
                Citation(
                    label=chunk.label,
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    page=chunk.page,
                    chunk_index=chunk.chunk_index,
                    quote=chunk.text[:300],
                    score=round(chunk.score, 4),
                )
            )
    return citations


def compute_confidence(chunks: list[RetrievedChunk], used_labels: set[str]) -> float:
    """用被引用片段的平均相似度作为置信度（0~1）。"""
    scores = [chunk.score for chunk in chunks if chunk.label in used_labels]
    if not scores:
        return 0.0
    return round(sum(scores) / len(scores), 4)
