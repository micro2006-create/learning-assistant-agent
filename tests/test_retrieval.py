"""检索层纯函数测试（不访问向量库与 API）。"""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_openai", reason="需要安装依赖后运行")

from core.models import RetrievedChunk  # noqa: E402
from core.retrieval import _mmr, _parse_query_list, format_context  # noqa: E402


def _chunk(chunk_id: str, score: float, label: str = "", embedding=None, page=None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="doc_1",
        filename="机器学习.pdf",
        text=f"片段内容 {chunk_id}",
        page=page,
        chunk_index=0,
        score=score,
        label=label,
        embedding=embedding,
    )


def test_parse_query_list() -> None:
    assert _parse_query_list('["A", "B", "C"]') == ["A", "B", "C"]
    assert _parse_query_list('```json\n["A"]\n```') == ["A"]
    assert _parse_query_list("这不是 JSON") == []


def test_format_context_contains_label_and_page() -> None:
    text = format_context([_chunk("c1", 0.8, label="S1", page=42)])
    assert "[S1]" in text
    assert "第42页" in text
    assert "0.80" in text


def test_mmr_prefers_relevant_and_limits_k() -> None:
    chunks = [
        _chunk("c1", 0.9, embedding=[1.0, 0.0]),
        _chunk("c2", 0.8, embedding=[0.0, 1.0]),
        _chunk("c3", 0.7, embedding=[1.0, 0.0]),
    ]
    selected = _mmr(chunks, query_vector=[1.0, 0.0], k=2, lambda_=0.5)
    assert len(selected) == 2
    assert selected[0].chunk_id == "c1"
    # 第二篇应与第一篇差异更大（c2 而非与 c1 重复的 c3）
    assert selected[1].chunk_id == "c2"
