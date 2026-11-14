"""学习助手 Agent 组装与流式问答。"""

from langchain.agents import create_agent
from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver

from agent.tools.agent_tools import TOOLS
from agent.tools.middleware import log_before_model, log_token_usage, monitor_tool, reset_token_ledger
from model.factory import chat_model
from utils.config_handler import agent_conf
from utils.logger_handler import logger
from utils.prompt_loader import load_system_prompts


class ReactAgent:
    """封装 create_agent：工具由模型自主决策，多轮记忆由 checkpointer 按 thread_id 维护。"""

    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompts(),
            tools=TOOLS,
            middleware=[monitor_tool, log_before_model, log_token_usage],
            checkpointer=InMemorySaver(),
        )
        logger.info("[Agent]初始化完成，可用工具：%s", [item.name for item in TOOLS])

    def execute_stream(self, query: str, thread_id: str = "default"):
        """流式输出最终回答的 token（stream_mode="messages" 是真·逐字输出）。"""
        reset_token_ledger()  # 单轮 token 台账，便于观察本轮的模型消耗
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": int(agent_conf.get("recursion_limit", 20)),
        }
        input_dict = {"messages": [{"role": "user", "content": query}]}
        for chunk, _metadata in self.agent.stream(input_dict, config=config, stream_mode="messages"):
            if not isinstance(chunk, AIMessageChunk):
                continue
            content = chunk.content
            if isinstance(content, str) and content:
                yield content
