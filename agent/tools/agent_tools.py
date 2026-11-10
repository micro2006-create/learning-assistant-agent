"""Agent 可调用的工具集（对外能力的唯一出口）。"""

from langchain_core.tools import tool

from agent.tools import quiz_service
from rag.rag_service import RagService
from utils.logger_handler import logger

rag_service = RagService()


@tool(description="从用户私有知识库检索与问题相关的原文片段，返回带 [S1] 编号的参考资料。回答知识性问题前必须先调用本工具。")
def search_knowledge_base(query: str) -> str:
    """query：检索语句，尽量包含用户问题里的关键术语（纯文本，不要加引号）。"""
    logger.info("[工具] search_knowledge_base: %s", query)
    return rag_service.search(query)


@tool(description="列出知识库中已有的全部文档：文件名、大小、是否已入库、片段总数。")
def list_documents() -> str:
    logger.info("[工具] list_documents")
    rows = rag_service.vector_store.list_documents()
    if not rows:
        return "知识库目前没有任何文档。"
    lines = [f"知识库共 {len(rows)} 份文档："]
    for index, row in enumerate(rows, start=1):
        state = "已入库" if row["indexed"] else "未入库"
        lines.append(f"{index}. {row['filename']}（{row['size_kb']}KB，{state}）")
    lines.append(f"向量片段总数：{rag_service.vector_store.count()}")
    return "\n".join(lines)


@tool(description="基于知识库内容生成练习题（单选/判断/填空），返回试卷编号和题目；标准答案不会展示给用户。")
def generate_quiz(
    topic: str,
    num_questions: int = 5,
    difficulty: str = "中等",
    question_type: str = "single_choice",
) -> str:
    """topic：出题主题；num_questions：题目数量（1~10）；difficulty：简单/中等/困难；question_type：single_choice / true_false / fill_blank。"""
    logger.info(
        "[工具] generate_quiz: topic=%s n=%s level=%s type=%s",
        topic,
        num_questions,
        difficulty,
        question_type,
    )
    hits = rag_service.vector_store.similarity_search(topic, k=8)
    if not hits:
        return "知识库中没有找到与该主题相关的资料，无法出题。请先补充资料，或换一个主题。"
    context = rag_service.build_context(hits)
    try:
        return quiz_service.generate_quiz(topic, context, num_questions, difficulty, question_type)
    except Exception:
        logger.exception("[工具] 出题失败")
        return "出题失败：模型没有返回合法题目，请换个主题或稍后重试。"


@tool(description="批改用户对某份试卷的作答，返回逐题对错、得分与错因。")
def grade_answers(answers: str, quiz_id: str = "") -> str:
    """answers：用户作答，支持「1-A 2-正确 3-填空答案」或 JSON；quiz_id：试卷编号，留空表示最近一份试卷。"""
    logger.info("[工具] grade_answers: quiz_id=%s", quiz_id)
    try:
        return quiz_service.grade_answers(answers, quiz_id)
    except ValueError as exc:
        return str(exc)


@tool(description="给出某份试卷的逐题解析，解析会标注原文依据。")
def explain_answers(quiz_id: str = "", question_ids: str = "") -> str:
    """quiz_id：试卷编号，留空表示最近一份试卷；question_ids：题号，逗号分隔（如 1,3），留空表示全部。"""
    logger.info("[工具] explain_answers: quiz_id=%s ids=%s", quiz_id, question_ids)
    try:
        return quiz_service.explain_answers(quiz_id, question_ids)
    except ValueError as exc:
        return str(exc)


TOOLS = [search_knowledge_base, list_documents, generate_quiz, grade_answers, explain_answers]
