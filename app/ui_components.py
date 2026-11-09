"""Streamlit 可复用 UI 组件：上传区、知识库列表、来源卡片、模型信息。"""

from __future__ import annotations

import streamlit as st

from core.config import settings
from core.dedup import get_registry
from core.models import IngestResult, IngestStatus
from utils.text import format_size


def render_model_info() -> None:
    """侧边栏底部展示当前模型配置，方便确认切换是否生效。"""
    st.caption(
        f"🤖 LLM：{settings.llm_model}　|　🧮 嵌入：{settings.embedding_model}（{settings.embedding_dims} 维）"
    )
    st.caption(f"检索：Top-{settings.top_k}，相似度阈值 {settings.score_threshold}，切块 {settings.chunk_size}/{settings.chunk_overlap}")


def render_upload_area() -> None:
    """上传区：多文件上传 + 逐个文件的结果反馈。"""
    st.subheader("📤 上传知识文件")
    uploaded_files = st.file_uploader(
        f"支持 PDF / TXT，单文件 ≤ {settings.max_file_mb}MB，重复文件自动跳过",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="file_uploader",
    )

    if uploaded_files and st.button("开始入库", type="primary", use_container_width=True):
        from core.ingest import ingest_file

        results: list[IngestResult] = []
        progress = st.progress(0.0, text="准备入库…")
        for index, file in enumerate(uploaded_files, start=1):
            progress.progress((index - 1) / len(uploaded_files), text=f"正在处理：{file.name}")
            results.append(ingest_file(file.getvalue(), file.name))
        progress.progress(1.0, text="处理完成")
        st.session_state["last_ingest_results"] = results

    render_ingest_results()


def render_ingest_results() -> None:
    """展示最近一次入库结果。"""
    results: list[IngestResult] | None = st.session_state.get("last_ingest_results")
    if not results:
        return
    for result in results:
        if result.status == IngestStatus.ADDED:
            st.success(f"✅ {result.filename}：{result.message}")
        elif result.status == IngestStatus.DUPLICATE:
            st.info(f"♻️ {result.filename}：{result.message}")
        else:
            st.error(f"❌ {result.filename}：{result.message}")


def render_kb_table() -> None:
    """知识库列表：文件名、大小、片段数、状态、入库时间。"""
    st.subheader("📚 知识库")
    records = get_registry().all()
    if not records:
        st.caption("知识库为空，请先上传文件。")
        return
    rows = [
        {
            "文件名": record.get("filename", "未命名"),
            "大小": format_size(int(record.get("size_bytes", 0))),
            "片段数": record.get("chunk_count", 0),
            "状态": record.get("status", "-"),
            "入库时间": str(record.get("created_at", "-")).replace("T", " "),
        }
        for record in records
    ]
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption(f"共 {len(records)} 份文档")


def render_sources(citations: list[dict]) -> None:
    """答案下方的来源卡片：可展开查看原文。"""
    if not citations:
        return
    with st.expander(f"📎 参考来源（{len(citations)}）", expanded=False):
        for citation in citations:
            page = f" 第 {citation.get('page')} 页" if citation.get("page") else ""
            score = citation.get("score", 0.0)
            st.markdown(f"**[{citation.get('label', '')}] 《{citation.get('filename', '')}》{page}**　相似度 {score:.2f}")
            st.caption(citation.get("quote", ""))
            st.divider()


def render_chat_history(messages: list[dict]) -> None:
    """渲染对话历史。"""
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("citations", []))
                meta = []
                if message.get("trace_id"):
                    meta.append(f"trace={message['trace_id']}")
                if message.get("confidence") is not None:
                    meta.append(f"置信度={message['confidence']:.2f}")
                if message.get("latency_ms"):
                    meta.append(f"耗时={message['latency_ms']}ms")
                if meta:
                    st.caption("　".join(meta))
