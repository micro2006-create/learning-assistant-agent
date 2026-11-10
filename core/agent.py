"""ReAct Agent 组装与问答编排。

职责：
1. 用 LangGraph 预置的 ReAct Agent 绑定工具与系统提示词；
2. 先识别意图：知识问答才做廉价预检索，零命中直接拒答（不调 LLM）；
   出题、批改、解析、文档列表等工具型请求直接交给 Agent；
3. 运行后校验引用合法性，生成来源卡片与置信度；
4. 全链路日志（trace_id、片段分数、耗时），便于回溯。
"""

from __future__ import annotations

import time
import uuid
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.prebuilt import create_react_agent

from core.citations import build_citations, compute_confidence, validate_citations
from core.config import settings
from core.dedup import get_registry
from core.factory import get_llm
from core.models import Answer
from core.prompts import (
    CITATION_WARNING,
    EMPTY_KB_MESSAGE,
    PROMPT_VERSION,
    REFUSAL_TEMPLATE,
    SYSTEM_PROMPT,
    UNGROUNDED_WARNING,
)
from core.retrieval import retrieve
from core.tools import TOOLS, get_recorded_chunks, record_chunks, reset_recorded_chunks
from utils.logger import get_logger, set_trace_id

log = get_logger(__name__)

# 工具型意图关键词：这些请求不靠向量检索判断相关性，直接交给 Agent 调工具
_DOC_LIST_KEYWORDS = ("有哪些文档", "哪些资料", "文档列表", "知识库里有什么", "列出文档", "列出所有文档")
_QUIZ_KEYWORDS = ("出题", "出道", "题目", "练习题", "练习", "测验", "小测", "刷题", "考考", "考你", "出几道", "几道题")
_GRADE_KEYWORDS = ("批改", "判分", "打分", "对答案", "我答", "我选", "作答", "答案对不对", "看看我答")
_EXPLAIN_KEYWORDS = ("解析", "讲解", "解释", "错因", "为什么错", "讲讲这道")

# 模型主动拒答的常见表述：用于标记 refused（UI 与统计需要），不代表答案内容有误
_REFUSAL_MARKERS = ("没有找到", "未找到", "无法回答", "无法确定", "没有足够", "资料不足", "无法提供")


def detect_intent(question: str) -> str:
    """识别用户意图：doc_list / quiz / grade / explain / qa。

    工具型意图不做「预检索零命中就拒答」，否则「帮我出 3 道题」这类指令
    会因为和文档内容没有字面相似度而被误拒。
    """
    text = question or ""
    if any(keyword in text for keyword in _DOC_LIST_KEYWORDS):
        return "doc_list"
    if any(keyword in text for keyword in _QUIZ_KEYWORDS):
        return "quiz"
    if any(keyword in text for keyword in _GRADE_KEYWORDS):
        return "grade"
    if any(keyword in text for keyword in _EXPLAIN_KEYWORDS):
        return "explain"
    return "qa"


def _build_agent():
    llm = get_llm()
    try:
        # langgraph >= 0.3 使用 prompt 参数
        return create_react_agent(llm, TOOLS, prompt=SYSTEM_PROMPT)
    except TypeError:
        # 兼容 langgraph 0.2.x 的 state_modifier 参数
        return create_react_agent(llm, TOOLS, state_modifier=SYSTEM_PROMPT)


@lru_cache(maxsize=1)
def get_assistant() -> "LearningAssistant":
    return LearningAssistant()


def _library_info() -> str:
    records = get_registry().all()
    if not records:
        return "当前知识库还没有任何文档。"
    names = "、".join(f"《{record.get('filename', '未命名')}》" for record in records[:10])
    suffix = " 等" if len(records) > 10 else ""
    return f"当前知识库共 {len(records)} 份文档：{names}{suffix}。"


def _extract_text(content) -> str:
    """兼容 str / 多段 content 两种模型输出格式。"""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def is_refusal_answer(text: str) -> bool:
    """判断模型输出是否为「主动拒答」：拒答模板的几种常见表述。"""
    return any(marker in (text or "") for marker in _REFUSAL_MARKERS)


class LearningAssistant:
    """对外唯一问答入口。"""

    def __init__(self) -> None:
        self._agent = _build_agent()

    def ask(self, question: str, history: list[tuple[str, str]] | None = None) -> Answer:
        start = time.perf_counter()
        trace_id = uuid.uuid4().hex[:8]
        set_trace_id(trace_id)
        reset_recorded_chunks()

        question = (question or "").strip()
        if not question:
            return Answer(answer="请输入你的问题。", refused=True, trace_id=trace_id, prompt_version=PROMPT_VERSION)

        # 空知识库：直接提示上传，不调模型
        if get_registry().count() == 0:
            return Answer(answer=EMPTY_KB_MESSAGE, refused=True, trace_id=trace_id, prompt_version=PROMPT_VERSION)

        intent = detect_intent(question)

        # 预检索仅用于知识问答；出题/批改/解析/文档列表由 Agent 调工具完成
        chunks = []
        if intent == "qa":
            try:
                chunks = retrieve(question)
            except Exception:
                log.exception("预检索失败")
                chunks = []
            record_chunks(chunks)
            if not chunks:
                log.info("预检索零命中，直接拒答: %s", question)
                return self._refuse(question, trace_id, start)

        # 组装历史消息（只保留最近 3 轮）
        messages = []
        for role, content in (history or [])[-6:]:
            messages.append(HumanMessage(content=content) if role == "user" else AIMessage(content=content))
        messages.append(HumanMessage(content=question))

        try:
            result = self._agent.invoke(
                {"messages": messages},
                config={"recursion_limit": settings.max_iterations * 2 + 3},
            )
            raw_answer = _extract_text(result["messages"][-1].content)
        except Exception:
            log.exception("Agent 执行失败: %s", question)
            latency = int((time.perf_counter() - start) * 1000)
            return Answer(
                answer="抱歉，回答过程中出现异常，请稍后重试。",
                refused=True,
                trace_id=trace_id,
                prompt_version=PROMPT_VERSION,
                latency_ms=latency,
            )

        # 引用校验（第二道防幻觉闸门）
        # 仅对知识问答做校验：出题/批改/解析是工具返回的结构化结果，
        # 其中的 [Sx] 是出题时记录的来源编号，不属于本轮检索结果，不能按伪造引用处理。
        recorded = get_recorded_chunks()
        if intent == "qa":
            cleaned, used_labels, invalid_labels = validate_citations(raw_answer, recorded)
        else:
            cleaned, used_labels, invalid_labels = raw_answer, set(), set()
        is_refusal_text = is_refusal_answer(cleaned)
        refused = False
        if invalid_labels and not used_labels:
            log.warning("答案引用全部非法，按拒答处理: %s", sorted(invalid_labels))
            return self._refuse(question, trace_id, start)
        if invalid_labels:
            cleaned += UNGROUNDED_WARNING
        elif intent == "qa" and not used_labels and not is_refusal_text:
            cleaned += CITATION_WARNING
        if is_refusal_text and not used_labels:
            # 模型依据提示词主动拒答：内容已说明原因，标记 refused 供 UI/统计使用
            refused = True
            log.info("模型主动拒答: trace=%s question=%s", trace_id, question)

        citations = build_citations(recorded, used_labels)
        if refused:
            confidence = 0.0
        elif used_labels:
            confidence = compute_confidence(recorded, used_labels)
        elif recorded:
            # 工具型回答（如出题）没有 [Sx] 引用，用检索片段平均分衡量参考资料质量
            confidence = round(sum(chunk.score for chunk in recorded) / len(recorded), 4)
        else:
            confidence = 0.0
        latency = int((time.perf_counter() - start) * 1000)
        log.info(
            "问答完成: trace=%s intent=%s latency=%sms 引用=%s 置信度=%.3f refused=%s",
            trace_id,
            intent,
            latency,
            sorted(used_labels),
            confidence,
            refused,
        )
        return Answer(
            answer=cleaned,
            citations=citations,
            refused=refused,
            confidence=confidence,
            trace_id=trace_id,
            prompt_version=PROMPT_VERSION,
            latency_ms=latency,
        )

    def _refuse(self, question: str, trace_id: str, start: float) -> Answer:
        latency = int((time.perf_counter() - start) * 1000)
        return Answer(
            answer=REFUSAL_TEMPLATE.format(question=question, library_info=_library_info()),
            refused=True,
            confidence=0.0,
            trace_id=trace_id,
            prompt_version=PROMPT_VERSION,
            latency_ms=latency,
        )
