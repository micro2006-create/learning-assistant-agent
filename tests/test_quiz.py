"""出题 / 批改 / 解析的纯逻辑测试（不调用 LLM）。"""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_openai", reason="需要安装依赖后运行")

from core.models import QuestionType, Quiz, QuizQuestion  # noqa: E402
from core.quiz import _normalize_answer, format_quiz_text, grade_quiz  # noqa: E402


def _quiz() -> Quiz:
    return Quiz(
        quiz_id="abc12345",
        topic="梯度下降",
        questions=[
            QuizQuestion(
                id="q1",
                type=QuestionType.SINGLE_CHOICE,
                stem="梯度方向指向？",
                options=["A. 函数增长最快方向", "B. 函数下降最快方向", "C. 零", "D. 任意"],
                answer_key="B",
                explanation="依据 [S1]：梯度反方向为下降最快方向。",
                source_labels=["S1"],
            ),
            QuizQuestion(
                id="q2",
                type=QuestionType.TRUE_FALSE,
                stem="学习率过大会导致震荡。",
                answer_key="正确",
                explanation="依据 [S2]。",
                source_labels=["S2"],
            ),
            QuizQuestion(
                id="q3",
                type=QuestionType.FILL_BLANK,
                stem="梯度下降的步长由____控制。",
                answer_key="学习率",
                explanation="依据 [S1]。",
                source_labels=["S1"],
            ),
        ],
    )


def test_normalize_answer() -> None:
    assert _normalize_answer("b", QuestionType.SINGLE_CHOICE) == "B"
    assert _normalize_answer("B.", QuestionType.SINGLE_CHOICE) == "B"
    assert _normalize_answer("true", QuestionType.TRUE_FALSE) == "正确"
    assert _normalize_answer("学习 率。", QuestionType.FILL_BLANK) == "学习率"


def test_grade_quiz() -> None:
    result = grade_quiz(_quiz(), {"q1": "B", "q2": "错误", "q3": "学习率"})
    assert result.total == 3
    assert result.correct_count == 2
    assert result.score == pytest.approx(66.7, abs=0.1)
    assert [item.is_correct for item in result.items] == [True, False, True]


def test_grade_quiz_unanswered() -> None:
    result = grade_quiz(_quiz(), {})
    assert result.correct_count == 0
    assert result.items[0].user_answer == "（未作答）"


def test_format_quiz_text_hides_answers() -> None:
    text = format_quiz_text(_quiz())
    assert "abc12345" in text
    assert "梯度方向指向" in text
    assert "答案" in text  # 提示语里出现"答案"可以，但不能出现标准答案本身
    assert "依据 [S1]" not in text
