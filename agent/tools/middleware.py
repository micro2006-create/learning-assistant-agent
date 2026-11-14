"""Agent 中间件：工具调用监控 + 模型调用台账（耗时 / token）。

分层很薄，但解决了排障时最常问的三个问题：
1. 模型这一轮到底调了哪个工具、传了什么参数、成功没有、花了多久；
2. 每次模型调用的 token 消耗是多少、本轮累计多少（成本与上下文膨胀的观测口）；
3. 每条阶段的耗时，便于定位是检索慢还是模型慢。
"""

import time
from typing import Callable

from langchain.agents import AgentState
from langchain.agents.middleware import after_model, before_model, wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from utils.logger_handler import logger

# 进程内累计的 token 台账：供 UI 展示与排查使用（不落盘，重启清零）
TOKEN_LEDGER: dict[str, int] = {
    "calls": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "total_tokens": 0,
}


def reset_token_ledger() -> None:
    """清零 token 台账（每轮问答开始时调用，便于统计单轮成本）。"""
    for key in TOKEN_LEDGER:
        TOKEN_LEDGER[key] = 0


@wrap_tool_call
def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    """工具执行监控：记录工具名、入参、成功/失败与耗时。"""
    name = request.tool_call["name"]
    logger.info("[工具监控]执行工具：%s", name)
    logger.info("[工具监控]传入参数：%s", request.tool_call["args"])
    started = time.perf_counter()
    try:
        result = handler(request)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.error("[工具监控]工具 %s 调用失败（耗时 %.0f ms）：%s", name, elapsed_ms, exc)
        raise
    elapsed_ms = (time.perf_counter() - started) * 1000
    logger.info("[工具监控]工具 %s 调用成功，耗时 %.0f ms", name, elapsed_ms)
    return result


@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> None:
    """模型执行前输出日志，便于回溯每轮推理。"""
    messages = state["messages"]
    logger.info("[模型调用]即将调用模型，携带 %s 条消息", len(messages))
    if messages and getattr(messages[-1], "content", None):
        content = str(messages[-1].content).strip()
        logger.debug("[模型调用]最后一条消息：%s", content[:200])
    return None


@after_model
def log_token_usage(state: AgentState, runtime: Runtime) -> None:
    """模型执行后记录本次 token 消耗，并累计到进程台账。"""
    messages = state.get("messages") or []
    if not messages:
        return None
    usage = getattr(messages[-1], "usage_metadata", None)
    if not usage:
        logger.debug("[模型台账]本次调用未返回 usage_metadata，跳过 token 统计")
        return None
    prompt_tokens = int(usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("output_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or prompt_tokens + completion_tokens)
    TOKEN_LEDGER["calls"] += 1
    TOKEN_LEDGER["input_tokens"] += prompt_tokens
    TOKEN_LEDGER["output_tokens"] += completion_tokens
    TOKEN_LEDGER["total_tokens"] += total_tokens
    logger.info(
        "[模型台账]本次 input=%s output=%s total=%s；累计调用 %s 次，累计 total=%s",
        prompt_tokens,
        completion_tokens,
        total_tokens,
        TOKEN_LEDGER["calls"],
        TOKEN_LEDGER["total_tokens"],
    )
    return None
