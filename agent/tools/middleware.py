"""Agent 中间件：工具调用监控 + 模型调用日志。"""

from typing import Callable

from langchain.agents import AgentState
from langchain.agents.middleware import before_model, wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from utils.logger_handler import logger


@wrap_tool_call
def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    """工具执行监控：记录工具名、入参、成功/失败。"""
    logger.info("[工具监控]执行工具：%s", request.tool_call["name"])
    logger.info("[工具监控]传入参数：%s", request.tool_call["args"])
    try:
        result = handler(request)
    except Exception as exc:
        logger.error("[工具监控]工具 %s 调用失败：%s", request.tool_call["name"], exc)
        raise
    logger.info("[工具监控]工具 %s 调用成功", request.tool_call["name"])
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
