"""拒答与引用校验测试（不调用真实模型）。"""

from __future__ import annotations

import pytest

pytest.importorskip("langgraph", reason="需要安装依赖后运行")

from core.agent import LearningAssistant, is_refusal_answer  # noqa: E402
from core.citations import extract_labels, validate_citations  # noqa: E402
from core.models import RetrievedChunk  # noqa: E402
from core.prompts import EMPTY_KB_MESSAGE  # noqa: E402


class _FakeRegistry:
    def __init__(self, count: int) -> None:
        self._count = count

    def count(self) -> int:
        return self._count

    def all(self) -> list[dict]:
        return [{"filename": "测试.pdf"}] if self._count else []


def _chunk(label: str = "S1") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1",
        doc_id="doc_1",
        filename="测试.pdf",
        text="原文内容",
        page=1,
        chunk_index=0,
        score=0.8,
        label=label,
    )


def test_extract_labels() -> None:
    assert extract_labels("结论 [S1]，依据 [S2] 和重复的 [S1]") == {"S1", "S2"}


def test_validate_removes_invalid_labels() -> None:
    cleaned, used, invalid = validate_citations("答案 [S1] 和 [S9]", [_chunk("S1")])
    assert invalid == {"S9"}
    assert used == {"S1"}
    assert "[S9]" not in cleaned


def test_is_refusal_answer() -> None:
    assert is_refusal_answer("知识库中没有找到足够的相关信息。")
    assert is_refusal_answer("无法回答这个问题。")
    assert not is_refusal_answer("梯度下降是沿着梯度反方向更新参数 [S1]。")


def test_empty_question(monkeypatch) -> None:
    assistant = object.__new__(LearningAssistant)
    answer = assistant.ask("   ")
    assert answer.refused is True


def test_empty_kb_refuses_without_llm(monkeypatch) -> None:
    assistant = object.__new__(LearningAssistant)
    monkeypatch.setattr("core.agent.get_registry", lambda: _FakeRegistry(0))
    answer = assistant.ask("什么是梯度下降？")
    assert answer.refused is True
    assert answer.answer == EMPTY_KB_MESSAGE


def test_zero_retrieval_refuses(monkeypatch) -> None:
    assistant = object.__new__(LearningAssistant)
    monkeypatch.setattr("core.agent.get_registry", lambda: _FakeRegistry(1))
    monkeypatch.setattr("core.agent.retrieve", lambda *args, **kwargs: [])
    answer = assistant.ask("知识库里没有的知识点")
    assert answer.refused is True
    assert "没有找到" in answer.answer
