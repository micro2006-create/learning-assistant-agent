"""Agent 可调用的工具集（唯一的事实来源与能力出口）。

工具设计原则：
- 只暴露必要能力，收窄模型自由度（无联网、无代码执行）；
- 检索结果记录下来，供上层做引用合法性校验；
- 出题 / 批改 / 解析共享 QuizStore，通过 quiz_id 串联，答案不外发。
"""

from __future__ import annotations

import json
import re
import threading

from langchain_core.tools import tool

from core.dedup import get_registry
from core.models import Quiz, RetrievedChunk
from core.quiz import (
    explain_quiz,
    format_quiz_text,
    generate_quiz as build_quiz,
    get_quiz_or_raise,
    grade_quiz,
)
from core.retrieval import format_context, retrieve
from utils.logger import get_logger

log = get_logger(__name__)

# 本次请求中所有被检索到的片段（Agent 可能多次调用工具，需要累积）
# 注意：LangGraph 的工具节点可能在独立线程执行，ContextVar 无法跨线程传递，
# 因此这里用「进程级列表 + 锁」。MVP 为单用户；多用户并发时需改为按 trace_id 隔离。
_RETRIEVED: list[RetrievedChunk] = []
_RETRIEVED_LOCK = threading.Lock()


def reset_recorded_chunks() -> None:
    with _RETRIEVED_LOCK:
        _RETRIEVED.clear()


def record_chunks(chunks: list[RetrievedChunk]) -> None:
    """记录本次请求检索到的片段（按 chunk_id 去重，保留最高分）。"""
    with _RETRIEVED_LOCK:
        index = {chunk.chunk_id: pos for pos, chunk in enumerate(_RETRIEVED)}
        for chunk in chunks:
            pos = index.get(chunk.chunk_id)
            if pos is None:
                _RETRIEVED.append(chunk)
                index[chunk.chunk_id] = len(_RETRIEVED) - 1
            elif chunk.score > _RETRIEVED[pos].score:
                _RETRIEVED[pos] = chunk


def get_recorded_chunks() -> list[RetrievedChunk]:
    with _RETRIEVED_LOCK:
        return list(_RETRIEVED)


@tool
def search_knowledge_base(query: str, k: int = 5) -> str:
    """检索用户私有知识库，返回带 [S1] 编号的原文片段。回答事实问题前必须先调用。

    Args:
        query: 检索语句，尽量包含关键术语。
        k: 返回片段数量，默认 5。
    """
    log.info("工具调用 search_knowledge_base: query=%s k=%s", query, k)
    chunks = retrieve(query, k=k)
    if not chunks:
        return "未检索到相关内容：知识库中可能没有与此问题相关的资料。"
    record_chunks(chunks)
    return format_context(chunks)


@tool
def list_documents() -> str:
    """列出知识库中已有的全部文档（文件名、片段数、入库时间）。"""
    log.info("工具调用 list_documents")
    records = get_registry().all()
    if not records:
        return "知识库目前没有任何文档。"
    lines = [f"知识库共 {len(records)} 份文档："]
    for index, record in enumerate(records, start=1):
        lines.append(
            f"{index}. 《{record.get('filename', '未命名')}》 片段数={record.get('chunk_count', 0)} 入库时间={record.get('created_at', '-')}"
        )
    return "\n".join(lines)


@tool
def generate_quiz(topic: str, num_questions: int = 5, difficulty: str = "中等", question_type: str = "single_choice") -> str:
    """基于知识库内容生成练习题。只依据检索到的原文出题，题目与答案分离。

    Args:
        topic: 出题主题。
        num_questions: 题目数量（1~10），默认 5。
        difficulty: 难度，可选 简单 / 中等 / 困难。
        question_type: 题型，single_choice（单选）/ true_false（判断）/ fill_blank（填空）。
    """
    log.info("工具调用 generate_quiz: topic=%s n=%s level=%s type=%s", topic, num_questions, difficulty, question_type)
    chunks = retrieve(topic, k=8)
    if not chunks:
        return "知识库中没有找到与该主题相关的资料，无法出题。请先补充文档，或换一个主题。"
    record_chunks(chunks)
    quiz = build_quiz(topic, chunks, num_questions=num_questions, difficulty=difficulty, question_type=question_type)
    return format_quiz_text(quiz)


def _parse_answers(quiz: Quiz, raw: str) -> dict[str, str]:
    """解析用户作答：支持 JSON 映射，也支持「1-A 2-正确 3-xxx」这类自然写法。"""
    text = (raw or "").strip()
    answers: dict[str, str] = {}

    # 1) 优先 JSON
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            for key, value in payload.items():
                key = str(key).strip()
                if key in {question.id for question in quiz.questions}:
                    answers[key] = str(value).strip()
                elif key.isdigit() and 1 <= int(key) <= len(quiz.questions):
                    answers[quiz.questions[int(key) - 1].id] = str(value).strip()
            if answers:
                return answers
    except (json.JSONDecodeError, TypeError):
        pass

    # 2) 自然写法：1-A 2-正确 3-答案
    pattern = re.compile(r"(?<!\d)(\d{1,2})\s*[-:：.、)）]\s*([^\s,，;；]+)")
    for match in pattern.finditer(text):
        index, value = int(match.group(1)), match.group(2).strip()
        if 1 <= index <= len(quiz.questions):
            answers[quiz.questions[index - 1].id] = value
    return answers


@tool
def grade_answers(quiz_id: str, answers: str) -> str:
    """批改用户对某份试卷的作答，返回逐题对错、得分与错因。

    Args:
        quiz_id: 试卷编号（出题时返回）。
        answers: 用户作答，JSON 映射（{"q1": "A"}）或自然写法（"1-A 2-正确 3-xxx"）。
    """
    log.info("工具调用 grade_answers: quiz_id=%s", quiz_id)
    quiz = get_quiz_or_raise(quiz_id)
    parsed = _parse_answers(quiz, answers)
    if not parsed:
        return "没有识别到有效作答，请按「1-A 2-正确 3-填空答案」的格式重新提交。"

    result = grade_quiz(quiz, parsed)
    lines = [f"批改结果（试卷 {result.quiz_id}）：{result.summary}", ""]
    for index, item in enumerate(result.items, start=1):
        mark = "✅" if item.is_correct else "❌"
        lines.append(f"{index}. {mark} 你的答案：{item.user_answer}；标准答案：{item.correct_answer}")
        if not item.is_correct and item.explanation:
            lines.append(f"   错因：{item.explanation}")
    lines.append("")
    lines.append("需要逐题解析可以告诉我题号。")
    return "\n".join(lines)


@tool
def explain_answers(quiz_id: str, question_ids: str = "") -> str:
    """给出试卷的逐题解析（引用原文片段）。

    Args:
        quiz_id: 试卷编号。
        question_ids: 题号，逗号分隔（如 "1,2"）；留空表示全部。
    """
    log.info("工具调用 explain_answers: quiz_id=%s ids=%s", quiz_id, question_ids)
    quiz = get_quiz_or_raise(quiz_id)
    ids = [item.strip() for item in question_ids.split(",") if item.strip()]
    return explain_quiz(quiz, ids)


TOOLS = [
    search_knowledge_base,
    list_documents,
    generate_quiz,
    grade_answers,
    explain_answers,
]
