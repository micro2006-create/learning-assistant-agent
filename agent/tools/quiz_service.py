"""出题 / 批改 / 解析的领域逻辑。

- 出题用 with_structured_output 让模型直接产出结构化题目，不需要正则清洗 JSON；
- 标准答案只留在内存里，返回给用户的文本不含答案；
- 客观题由代码判分（稳定、可复现），试卷用 quiz_id 关联后续批改与解析，默认取最近一份。
"""

import json
import re
import uuid
from typing import Literal

from pydantic import BaseModel, Field

from model.factory import structured_chat_model
from utils.logger_handler import logger
from utils.prompt_loader import load_quiz_prompts


class _QuizQuestion(BaseModel):
    """模型输出的单道题（结构化输出 schema）。"""

    type: Literal["single_choice", "true_false", "fill_blank"] = Field(default="single_choice", description="题型")
    stem: str = Field(description="题干，表述清晰无歧义")
    options: list[str] = Field(default_factory=list, description="单选题的四个选项；判断题/填空题留空")
    answer_key: str = Field(description="标准答案：单选填 A/B/C/D；判断填 正确/错误；填空填原文答案")
    explanation: str = Field(default="", description="答案依据，1~3 句话，标注参考片段编号如 [S1]")
    source_labels: list[str] = Field(default_factory=list, description="依据的参考片段编号，如 ['S1']")


class _Quiz(BaseModel):
    """整份试卷（结构化输出 schema）。"""

    questions: list[_QuizQuestion] = Field(default_factory=list)


_TYPE_LABEL = {
    "single_choice": "单选题",
    "true_false": "判断题",
    "fill_blank": "填空题",
}
_TYPE_ALIASES = {
    "single_choice": "single_choice",
    "单选题": "single_choice",
    "true_false": "true_false",
    "判断题": "true_false",
    "fill_blank": "fill_blank",
    "填空题": "fill_blank",
}
_DIFFICULTY = {"简单": "简单", "容易": "简单", "中等": "中等", "困难": "困难", "难": "困难"}

# 内存试卷仓库（个人使用，单进程）；quiz_id -> 试卷
_QUIZZES: dict[str, dict] = {}
_LATEST_QUIZ_ID = ""


def _latest_or(quiz_id: str) -> dict:
    quiz = _QUIZZES.get(quiz_id or _LATEST_QUIZ_ID)
    if quiz is None:
        raise ValueError("试卷不存在或已过期，请先让我出题。")
    return quiz


def _format_options(options: list[str]) -> list[str]:
    """统一给选项加 A./B./C./D. 前缀（模型可能只返回纯文本选项）。"""
    letters = "ABCDEFGH"
    formatted: list[str] = []
    for index, option in enumerate(options[: len(letters)]):
        text = re.sub(r"^[A-Ha-h][.、)）:：\s]+", "", str(option).strip()).strip()
        formatted.append(f"{letters[index]}. {text}")
    return formatted


def generate_quiz(
    topic: str,
    context: str,
    num_questions: int = 5,
    difficulty: str = "中等",
    question_type: str = "single_choice",
) -> str:
    """生成试卷并返回展示给用户的题面文本（不含标准答案）。"""
    global _LATEST_QUIZ_ID

    total = max(1, min(int(num_questions or 5), 10))
    quiz_type = _TYPE_ALIASES.get(str(question_type).strip(), "single_choice")
    prompt = load_quiz_prompts().format(
        num_questions=total,
        question_type=_TYPE_LABEL[quiz_type],
        difficulty=_DIFFICULTY.get(str(difficulty).strip(), "中等"),
        topic=topic,
        context=context,
    )

    structured_model = structured_chat_model.with_structured_output(_Quiz, method="function_calling")
    result = structured_model.invoke(prompt)
    questions = []
    for question in result.questions:
        if not question.stem.strip() or not question.answer_key.strip():
            continue
        payload = question.model_dump()
        payload["options"] = _format_options(payload.get("options") or [])
        questions.append(payload)
    if not questions:
        raise ValueError("模型没有生成有效题目")

    quiz_id = uuid.uuid4().hex[:8]
    _QUIZZES[quiz_id] = {"quiz_id": quiz_id, "topic": topic, "questions": questions}
    _LATEST_QUIZ_ID = quiz_id
    logger.info("[出题]quiz_id=%s 题数=%s 主题=%s", quiz_id, len(questions), topic)

    lines = [f"试卷编号：{quiz_id}", f"主题：{topic}", ""]
    for index, question in enumerate(questions, start=1):
        label = _TYPE_LABEL.get(question["type"], "单选题")
        lines.append(f"{index}.【{label}】{question['stem']}")
        for option in question.get("options") or []:
            lines.append(f"   {option}")
        lines.append("")
    lines.append("作答后把答案发给我（例如：1-A 2-正确 3-填空答案），我来批改。")
    return "\n".join(lines)


def _parse_answers(total: int, raw: str) -> dict[int, str]:
    """解析用户作答：支持 JSON 映射，也支持「1-A 2-正确 3-xxx」的自然写法。"""
    text = (raw or "").strip()
    answers: dict[int, str] = {}

    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            for key, value in payload.items():
                key = str(key).strip().lstrip("qQ")
                if key.isdigit() and 1 <= int(key) <= total:
                    answers[int(key)] = str(value).strip()
            if answers:
                return answers
    except (json.JSONDecodeError, TypeError):
        pass

    pattern = re.compile(r"(\d{1,2})\s*[-:：.、)）]\s*([^\s,，;；]+)")
    for match in pattern.finditer(text):
        index = int(match.group(1))
        if 1 <= index <= total:
            answers[index] = match.group(2).strip()
    return answers


def _normalize_answer(value: str, quiz_type: str) -> str:
    text = str(value or "").strip()
    if quiz_type == "single_choice":
        match = re.search(r"[A-Da-d]", text)
        return match.group(0).upper() if match else text.upper()
    if quiz_type == "true_false":
        mapping = {
            "正确": "正确", "对": "正确", "是": "正确", "t": "正确", "true": "正确",
            "错误": "错误", "错": "错误", "否": "错误", "f": "错误", "false": "错误",
        }
        return mapping.get(text.lower(), text)
    # 填空题：去掉空白与标点，忽略大小写
    return re.sub(r"[\s，。；：、,.;:!?！？\"'“”‘’()（）]", "", text).lower()


def grade_answers(answers: str, quiz_id: str = "") -> str:
    """按标准答案批改，返回逐题对错、得分与错因。"""
    quiz = _latest_or(quiz_id)
    questions = quiz["questions"]
    parsed = _parse_answers(len(questions), answers)
    if not parsed:
        return "没有识别到有效作答，请按「1-A 2-正确 3-填空答案」的格式重新提交。"

    lines = []
    correct = 0
    for index, question in enumerate(questions, start=1):
        user_answer = parsed.get(index, "")
        is_correct = bool(user_answer) and (
            _normalize_answer(user_answer, question["type"]) == _normalize_answer(question["answer_key"], question["type"])
        )
        correct += int(is_correct)
        lines.append(f"{index}. {'✅' if is_correct else '❌'} 你的答案：{user_answer or '（未作答）'}；标准答案：{question['answer_key']}")
        if not is_correct and question.get("explanation"):
            lines.append(f"   错因：{question['explanation']}")

    total = len(questions)
    score = round(correct / total * 100, 1) if total else 0.0
    logger.info("[批改]quiz_id=%s 正确=%s/%s", quiz["quiz_id"], correct, total)
    header = f"批改结果（试卷 {quiz['quiz_id']}）：共 {total} 题，答对 {correct} 题，得分 {score} 分。"
    return header + "\n\n" + "\n".join(lines) + "\n\n需要逐题解析可以告诉我题号。"


def explain_answers(quiz_id: str = "", question_ids: str = "") -> str:
    """返回逐题解析（含原文依据编号），不指定题号时返回全部。"""
    quiz = _latest_or(quiz_id)
    questions = quiz["questions"]

    if question_ids.strip():
        wanted = {int(item) for item in re.findall(r"\d+", question_ids)}
        selected = [(index, question) for index, question in enumerate(questions, start=1) if index in wanted]
        if not selected:
            return "没有找到对应的题号，请检查后重试。"
    else:
        selected = list(enumerate(questions, start=1))

    lines = [f"试卷 {quiz['quiz_id']} 解析："]
    for index, question in selected:
        explanation = question.get("explanation") or "（该题未生成解析，可依据来源片段自行复盘）"
        labels = "".join(f"[{label}]" for label in question.get("source_labels") or [])
        if labels and labels not in explanation:
            explanation = f"{explanation} {labels}"
        lines.append(f"\n{index}. {question['stem']}")
        lines.append(f"标准答案：{question['answer_key']}")
        lines.append(f"解析：{explanation}")
    return "\n".join(lines)
