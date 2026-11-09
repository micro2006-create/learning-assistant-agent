"""出题 / 批改 / 解析的领域逻辑。

- 出题严格基于检索片段，题目与标准答案分离返回；
- 试卷存内存 QuizStore（带 TTL），通过 quiz_id 关联后续批改与解析；
- 客观题由代码判分（稳定、可复现），主观题预留 LLM 批改提示词。
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid

from core.factory import get_llm
from core.models import GradeItem, GradeResult, QuestionType, Quiz, QuizQuestion
from core.prompts import QUIZ_GENERATION_PROMPT
from core.retrieval import format_context
from utils.exceptions import QuizError
from utils.logger import get_logger

log = get_logger(__name__)

QUIZ_TTL_SECONDS = 2 * 60 * 60  # 试卷有效期 2 小时

_DIFFICULTY_ALIASES = {"简单": "简单", "容易": "简单", "easy": "简单", "中等": "中等", "medium": "中等", "困难": "困难", "难": "困难", "hard": "困难"}
_TYPE_ALIASES = {
    "single_choice": "单选题",
    "单选题": "单选题",
    "true_false": "判断题",
    "判断题": "判断题",
    "fill_blank": "填空题",
    "填空题": "填空题",
}


class QuizStore:
    """内存试卷仓库（线程安全 + TTL）。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._items: dict[str, tuple[float, Quiz]] = {}

    def save(self, quiz: Quiz) -> None:
        with self._lock:
            self._cleanup_locked()
            self._items[quiz.quiz_id] = (time.time(), quiz)
            log.info("试卷已保存: id=%s 题数=%s", quiz.quiz_id, len(quiz.questions))

    def get(self, quiz_id: str) -> Quiz | None:
        with self._lock:
            self._cleanup_locked()
            item = self._items.get(quiz_id)
            return item[1] if item else None

    def delete(self, quiz_id: str) -> None:
        with self._lock:
            self._items.pop(quiz_id, None)

    def count(self) -> int:
        with self._lock:
            return len(self._items)

    def _cleanup_locked(self) -> None:
        now = time.time()
        expired = [key for key, (created, _) in self._items.items() if now - created > QUIZ_TTL_SECONDS]
        for key in expired:
            self._items.pop(key, None)
            log.info("清理过期试卷: %s", key)


_store = QuizStore()


def get_store() -> QuizStore:
    return _store


def _parse_json(raw: str) -> dict:
    """从 LLM 输出中解析 JSON（兼容 ```json 代码块与前后废话）。"""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise QuizError("模型未返回合法 JSON", user_message="出题失败：模型返回格式异常，请重试。")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise QuizError(f"JSON 解析失败: {exc}", user_message="出题失败：模型返回格式异常，请重试。") from exc


def generate_quiz(
    topic: str,
    chunks: list,
    num_questions: int = 5,
    difficulty: str = "中等",
    question_type: str = "single_choice",
) -> Quiz:
    """基于检索片段出题，返回试卷对象（标准答案存在对象内部，不外发给用户）。"""
    if not chunks:
        raise QuizError("无可用片段，无法出题", user_message="知识库中没有找到与主题相关的资料，无法出题。")

    num_questions = max(1, min(int(num_questions or 5), 10))
    difficulty_label = _DIFFICULTY_ALIASES.get(str(difficulty).strip().lower(), "中等")
    type_label = _TYPE_ALIASES.get(str(question_type).strip(), "单选题")
    prompt = QUIZ_GENERATION_PROMPT.format(
        num_questions=num_questions,
        question_type=type_label,
        difficulty=difficulty_label,
        topic=topic,
        context=format_context(chunks),
    )

    last_error: Exception | None = None
    for attempt in range(1, 3):  # 最多重试一次
        try:
            reply = get_llm().invoke(prompt)
            payload = _parse_json(str(getattr(reply, "content", reply)))
            questions = _build_questions(payload.get("questions", []))
            if not questions:
                raise QuizError("题目列表为空", user_message="出题失败：模型没有产出有效题目，请调整主题后重试。")
            quiz = Quiz(quiz_id=uuid.uuid4().hex[:8], topic=topic, questions=questions)
            _store.save(quiz)
            log.info("出题成功: topic=%s 题数=%s 第%s次尝试", topic, len(questions), attempt)
            return quiz
        except Exception as exc:
            last_error = exc
            log.warning("出题第 %s 次尝试失败: %s", attempt, exc)
    raise QuizError(
        f"出题失败: {last_error}",
        user_message="出题失败，模型多次未返回合法结果，请稍后重试或更换主题。",
    )


def _build_questions(raw_questions: list) -> list[QuizQuestion]:
    questions: list[QuizQuestion] = []
    for index, item in enumerate(raw_questions, start=1):
        if not isinstance(item, dict):
            continue
        stem = str(item.get("stem", "")).strip()
        if not stem:
            continue
        qtype = str(item.get("type", "single_choice")).strip()
        question = QuizQuestion(
            id=str(item.get("id") or f"q{index}"),
            type=QuestionType(qtype) if qtype in {t.value for t in QuestionType} else QuestionType.SINGLE_CHOICE,
            stem=stem,
            options=[str(option) for option in item.get("options", [])],
            answer_key=str(item.get("answer_key", "")).strip(),
            explanation=str(item.get("explanation", "")).strip(),
            source_labels=[str(label) for label in item.get("source_labels", [])],
        )
        if not question.answer_key:
            continue
        questions.append(question)
    return questions


def _normalize_answer(value: str, qtype: QuestionType) -> str:
    text = str(value or "").strip()
    if qtype == QuestionType.SINGLE_CHOICE:
        match = re.search(r"[A-Da-d]", text)
        return match.group(0).upper() if match else text.upper()
    if qtype == QuestionType.TRUE_FALSE:
        mapping = {"正确": "正确", "对": "正确", "是": "正确", "t": "正确", "true": "正确", "错误": "错误", "错": "错误", "否": "错误", "f": "错误", "false": "错误"}
        return mapping.get(text.lower().strip(), text)
    # 填空题：去空白与标点，忽略大小写
    return re.sub(r"[\s，。；：、,.;:!?！？\"'“”‘’()（）]", "", text).lower()


def grade_quiz(quiz: Quiz, answers: dict[str, str]) -> GradeResult:
    """按标准答案批改，返回逐题结果与总分。"""
    items: list[GradeItem] = []
    for question in quiz.questions:
        user_answer = str(answers.get(question.id, "")).strip()
        correct = bool(user_answer) and _normalize_answer(user_answer, question.type) == _normalize_answer(question.answer_key, question.type)
        items.append(
            GradeItem(
                question_id=question.id,
                stem=question.stem,
                user_answer=user_answer or "（未作答）",
                correct_answer=question.answer_key,
                is_correct=correct,
                explanation=question.explanation,
                source_labels=question.source_labels,
            )
        )
    correct_count = sum(1 for item in items if item.is_correct)
    total = len(items)
    score = round(correct_count / total * 100, 1) if total else 0.0
    result = GradeResult(
        quiz_id=quiz.quiz_id,
        total=total,
        correct_count=correct_count,
        score=score,
        items=items,
        summary=f"共 {total} 题，答对 {correct_count} 题，得分 {score} 分。",
    )
    log.info("批改完成: quiz_id=%s 正确=%s/%s", quiz.quiz_id, correct_count, total)
    return result


def explain_quiz(quiz: Quiz, question_ids: list[str] | None = None) -> str:
    """返回逐题解析（优先使用出题时生成的 explanation）。"""
    selected = quiz.questions
    if question_ids:
        wanted = {str(item).strip() for item in question_ids}
        selected = [question for question in quiz.questions if question.id in wanted]
    if not selected:
        return "没有找到对应的题目，请检查题号。"

    lines: list[str] = [f"试卷 {quiz.quiz_id} 解析："]
    for index, question in enumerate(selected, start=1):
        labels = "".join(f"[{label}]" for label in question.source_labels)
        lines.append(f"\n{index}. {question.stem}")
        lines.append(f"标准答案：{question.answer_key}")
        explanation = question.explanation or "（该题暂无生成解析，可依据来源片段自行复盘。）"
        lines.append(f"解析：{explanation} {labels}".strip())
    return "\n".join(lines)


def format_quiz_text(quiz: Quiz) -> str:
    """把试卷格式化为用户可读文本（不含标准答案）。"""
    lines: list[str] = [f"试卷编号：{quiz.quiz_id}", f"主题：{quiz.topic}", ""]
    for index, question in enumerate(quiz.questions, start=1):
        lines.append(f"{index}.（{question.type.value}）{question.stem}")
        for option in question.options:
            lines.append(f"   {option}")
        lines.append("")
    lines.append("作答完成后请把答案发给我（例如：1-A 2-正确 3-填空答案），我来批改并给出解析。")
    return "\n".join(lines)


def get_quiz_or_raise(quiz_id: str) -> Quiz:
    quiz = _store.get(quiz_id)
    if quiz is None:
        raise QuizError(
            f"试卷不存在或已过期: {quiz_id}",
            user_message="试卷不存在或已过期（有效期 2 小时），请重新出题。",
        )
    return quiz
