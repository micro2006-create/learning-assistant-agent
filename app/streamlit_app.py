"""Streamlit 应用入口。

启动：streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# 保证从项目根目录导入 core / utils
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.ui_components import (  # noqa: E402
    render_chat_history,
    render_kb_table,
    render_model_info,
    render_sources,
    render_upload_area,
)
from core.config import settings  # noqa: E402
from utils.exceptions import AppError  # noqa: E402
from utils.logger import get_logger, setup_logging  # noqa: E402

log = get_logger(__name__)

st.set_page_config(page_title=f"{settings.app_name} · 个人学习助手", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner=False)
def bootstrap() -> list[str]:
    """初始化日志与目录，返回配置问题列表（只执行一次）。"""
    settings.ensure_dirs()
    setup_logging(settings)
    log.info("应用启动: %s v%s", settings.app_name, settings.app_version)
    return settings.validate_required()


@st.cache_resource(show_spinner=False)
def load_assistant():
    from core.agent import get_assistant

    return get_assistant()


def init_session() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []


def main() -> None:
    problems = bootstrap()
    init_session()

    st.title(f"📚 {settings.app_name}")
    st.caption("基于私有知识库的中文学习助手：上传资料 → 提问 → 出题 → 批改 → 解析，答案可溯源、无依据会拒答。")

    if problems:
        st.error("配置不完整：" + "；".join(problems))
        st.info("请把 `.env.example` 复制为 `.env`，填入阿里云百炼 API Key 后重启应用。")
        st.stop()

    with st.sidebar:
        st.header("🗂 知识库管理")
        render_model_info()
        st.divider()
        try:
            render_upload_area()
        except Exception:
            log.exception("上传处理异常")
            st.error("上传处理失败，请查看日志后重试。")
        st.divider()
        try:
            render_kb_table()
        except Exception:
            log.exception("知识库列表渲染失败")
            st.error("知识库列表加载失败。")
        st.divider()
        if st.button("🧹 清空对话", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    render_chat_history(st.session_state["messages"])

    prompt = st.chat_input("输入你的问题，或说「帮我出 5 道关于第 3 章的题」")
    if not prompt:
        return

    history = [(message["role"], message["content"]) for message in st.session_state["messages"]]
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("正在检索知识库并思考…"):
            try:
                answer = load_assistant().ask(prompt, history=history)
            except AppError as exc:
                log.exception("业务异常: %s", prompt)
                st.error(exc.user_message)
                st.session_state["messages"].append({"role": "assistant", "content": exc.user_message, "citations": []})
                return
            except Exception:
                log.exception("问答出现未预期异常: %s", prompt)
                message = "抱歉，回答过程中出现异常，请稍后重试。"
                st.error(message)
                st.session_state["messages"].append({"role": "assistant", "content": message, "citations": []})
                return

        st.markdown(answer.answer)
        citations = [citation.model_dump() for citation in answer.citations]
        render_sources(citations)
        st.caption(f"trace={answer.trace_id}　置信度={answer.confidence:.2f}　耗时={answer.latency_ms}ms")

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": answer.answer,
                "citations": citations,
                "trace_id": answer.trace_id,
                "confidence": answer.confidence,
                "latency_ms": answer.latency_ms,
            }
        )


if __name__ == "__main__":
    main()
