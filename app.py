"""学习助手 Streamlit 入口：python -m streamlit run app.py（或双击 run.bat）。"""

import uuid

import streamlit as st

from utils.config_handler import LLM_API_KEY, rag_conf
from utils.logger_handler import logger

st.set_page_config(page_title="学习助手", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="正在初始化知识库（首次运行会下载本地嵌入模型，约 95MB）…")
def bootstrap():
    """初始化知识库与 Agent，只执行一次。返回 (agent, rag_service, 错误信息)。"""
    if not LLM_API_KEY:
        return None, None, "缺少 LLM_API_KEY：请把 .env.example 复制为 .env 并填入 DeepSeek API Key，然后重启。"

    from agent.react_agent import ReactAgent
    from agent.tools.agent_tools import rag_service

    try:
        stats = rag_service.vector_store.load_document()
        logger.info("[启动]知识库扫描完成: %s", stats)
    except Exception as exc:
        logger.exception("[启动]知识库初始化失败")
        return None, None, f"知识库初始化失败：{exc}"

    try:
        agent = ReactAgent()
    except Exception as exc:
        logger.exception("[启动]Agent 初始化失败")
        return None, None, f"Agent 初始化失败：{exc}"
    return agent, rag_service, ""


def render_sources(sources: list[dict]) -> None:
    """答案下方的参考来源卡片，可展开查看原文片段。"""
    if not sources:
        return
    with st.expander(f"📎 参考来源（{len(sources)}）", expanded=False):
        for source in sources:
            page = f" 第 {source['page']} 页" if source.get("page") else ""
            st.markdown(f"**[{source['label']}] 《{source['filename']}》{page}**　相似度 {source['score']:.2f}")
            st.caption(source["quote"])
            st.divider()


def render_sidebar(rag_service) -> None:
    with st.sidebar:
        st.header("📤 上传资料")
        uploaded = st.file_uploader(
            "支持 PDF / TXT，重复内容会自动跳过",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )
        if uploaded and st.button("开始入库", type="primary", width="stretch"):
            with st.spinner("正在解析并向量化…"):
                results = [rag_service.vector_store.add_upload(file.getvalue(), file.name) for file in uploaded]
            for result in results:
                if result["status"] == "added":
                    st.success(f"✅ {result['filename']} 已入库")
                elif result["status"] == "duplicate":
                    st.info(f"♻️ {result['filename']} 已存在，跳过")
                else:
                    st.error(f"❌ {result['filename']} 入库失败，请查看日志 logs/")

        st.divider()
        st.header("📚 知识库")
        rows = rag_service.vector_store.list_documents()
        if rows:
            st.dataframe(
                [
                    {"文件": row["filename"], "大小(KB)": row["size_kb"], "状态": "已入库" if row["indexed"] else "未入库"}
                    for row in rows
                ],
                hide_index=True,
                width="stretch",
            )
            st.caption(f"共 {len(rows)} 份文档，{rag_service.vector_store.count()} 个向量片段")
        else:
            st.caption("知识库为空，先上传 PDF / TXT 吧。")

        st.divider()
        st.caption(f"🤖 对话模型：{rag_conf.get('chat_model_name')}")
        st.caption(f"🧮 嵌入模型：{rag_conf.get('embedding_model_name')}（本地）")

        if st.button("🧹 清空对话", width="stretch"):
            st.session_state["messages"] = []
            st.session_state["thread_id"] = uuid.uuid4().hex
            st.rerun()


def main() -> None:
    agent, rag_service, error = bootstrap()

    st.title("📚 学习助手")
    st.caption("基于私有知识库的中文学习助手：上传资料 → 提问 → 出题 → 批改 → 解析；回答带引用，没有依据会拒答。")

    if error:
        st.error(error)
        st.stop()

    messages = st.session_state.setdefault("messages", [])
    st.session_state.setdefault("thread_id", uuid.uuid4().hex)

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])

    render_sidebar(rag_service)

    prompt = st.chat_input("输入你的问题，或说「帮我出 5 道关于深度学习的单选题」")
    if not prompt:
        return

    messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    rag_service.reset_sources()
    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(agent.execute_stream(prompt, st.session_state["thread_id"]))
        except Exception:
            logger.exception("[问答]执行异常: %s", prompt)
            st.error("回答过程中出现异常，请查看 logs/ 后重试。")
            messages.append({"role": "assistant", "content": "回答过程中出现异常，请稍后重试。", "sources": []})
            return

        sources = rag_service.get_sources()
        render_sources(sources)

    messages.append({"role": "assistant", "content": answer, "sources": sources})


if __name__ == "__main__":
    main()

