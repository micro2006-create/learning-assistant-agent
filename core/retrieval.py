"""检索层：召回 → 阈值过滤 → MMR 重排 → 结构化输出。

关键设计：
- 低于阈值的候选全部丢弃，零命中返回空列表，由上层直接拒答（第一道防幻觉闸门）；
- 最终结果打上 [S1]/[S2] 编号，供答案引用与来源卡片使用；
- 可选查询改写（use_query_rewrite），提升中文口语提问的召回率。
"""

from __future__ import annotations

import json
import math
import re
from typing import Iterable

from core.config import settings
from core.factory import get_embeddings, get_llm
from core.models import RetrievedChunk
from core.prompts import QUERY_REWRITE_PROMPT
from core.vectorstore import query as vector_query
from utils.logger import get_logger

log = get_logger(__name__)


def _dot(a: Iterable[float], b: Iterable[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: list[float]) -> float:
    return math.sqrt(sum(x * x for x in a)) or 1.0


def _cosine(a: list[float], b: list[float]) -> float:
    return _dot(a, b) / (_norm(a) * _norm(b))


def _mmr(candidates: list[RetrievedChunk], query_vector: list[float], k: int, lambda_: float) -> list[RetrievedChunk]:
    """最大边际相关性重排：兼顾相关性与多样性，避免同一段文字重复占位。"""
    selected: list[RetrievedChunk] = []
    pool = [item for item in candidates if item.embedding]
    while pool and len(selected) < k:
        best_index, best_score = 0, float("-inf")
        for index, candidate in enumerate(pool):
            relevance = candidate.score if not candidate.embedding else _cosine(candidate.embedding, query_vector)
            if selected:
                redundancy = max(_cosine(candidate.embedding, item.embedding) for item in selected)  # type: ignore[arg-type]
            else:
                redundancy = 0.0
            score = lambda_ * relevance - (1 - lambda_) * redundancy
            if score > best_score:
                best_index, best_score = index, score
        selected.append(pool.pop(best_index))
    return selected


def _parse_query_list(raw: str) -> list[str]:
    """解析 LLM 返回的查询数组，容错处理代码块标记。"""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    match = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if not match:
        return []
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [str(item).strip() for item in payload if str(item).strip()][:3]


def rewrite_queries(question: str) -> list[str]:
    """把用户问题改写成多条检索式（失败时降级为原问题）。"""
    if not settings.use_query_rewrite:
        return [question]
    try:
        reply = get_llm().invoke(QUERY_REWRITE_PROMPT.format(question=question))
        queries = _parse_query_list(str(getattr(reply, "content", reply)))
        return queries or [question]
    except Exception:
        log.warning("查询改写失败，降级为原问题", exc_info=True)
        return [question]


def retrieve(question: str, k: int | None = None, doc_ids: list[str] | None = None) -> list[RetrievedChunk]:
    """执行检索，返回带编号的片段；无相关内容时返回空列表。"""
    top_k = k or settings.top_k
    queries = rewrite_queries(question)
    embedder = get_embeddings()

    merged: dict[str, RetrievedChunk] = {}
    first_vector: list[float] | None = None
    for query_text in queries:
        try:
            vector = embedder.embed_query(query_text)
        except Exception:
            log.exception("查询向量化失败: %s", query_text)
            continue
        if first_vector is None:
            first_vector = vector
        for chunk in vector_query(vector, k=settings.recall_k, doc_ids=doc_ids):
            existing = merged.get(chunk.chunk_id)
            if existing is None or chunk.score > existing.score:
                merged[chunk.chunk_id] = chunk

    candidates = [item for item in merged.values() if item.score >= settings.score_threshold]
    candidates.sort(key=lambda item: item.score, reverse=True)
    log.info(
        "检索完成: 改写条数=%s 召回=%s 过阈值=%s 阈值=%.2f",
        len(queries),
        len(merged),
        len(candidates),
        settings.score_threshold,
    )
    log.debug("候选分数: %s", [(item.chunk_id, round(item.score, 3)) for item in candidates])

    if not candidates:
        return []

    # 多查询时已按最高分合并，这里用第一条查询向量做 MMR
    if first_vector is None:
        first_vector = embedder.embed_query(queries[0])
    selected = _mmr(candidates, first_vector, top_k, settings.mmr_lambda)

    for index, chunk in enumerate(selected, start=1):
        chunk.label = f"S{index}"
        chunk.embedding = None  # 不向下游传递向量
    log.info("最终返回片段: %s", ", ".join(f"{c.label}:{c.filename}:p{c.page}" for c in selected))
    return selected


def format_context(chunks: list[RetrievedChunk]) -> str:
    """把片段格式化成提示词里的【参考资料】。"""
    blocks: list[str] = []
    for chunk in chunks:
        location = f"《{chunk.filename}》" + (f" 第{chunk.page}页" if chunk.page else "")
        blocks.append(f"[{chunk.label}] {location}（相似度 {chunk.score:.2f}）\n{chunk.text}")
    return "\n\n".join(blocks)


def context_to_citations(chunks: list[RetrievedChunk], labels: set[str] | None = None) -> list:
    """把片段转成来源卡片（可按实际引用的编号过滤）。"""
    from core.models import Citation

    citations: list[Citation] = []
    for chunk in chunks:
        if labels is not None and chunk.label not in labels:
            continue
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
