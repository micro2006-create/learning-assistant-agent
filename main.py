"""学习助手 HTTP API（FastAPI）：把 RAG / Agent 能力暴露为可调用的服务。

启动（本地）：
    .venv\\Scripts\\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
    # 或双击 run_api.bat

接口文档（Swagger UI）：
    http://127.0.0.1:8000/docs

设计要点：
- 懒加载：/health 不依赖模型初始化；LLM Key 缺失时 /chat 返回 503 而不是启动失败；
- 知识库预热放后台线程：向量库为空时自动入库，不阻塞服务启动；
- /chat 普通 JSON、/chat/stream 走 SSE（对应 Agent 的逐字流式输出）。
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from utils.logger_handler import logger


# ---------------- 数据模型 ----------------
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")
    session_id: str = Field("default", description="多轮会话 ID，同一 ID 共享上下文")


class ChatResponse(BaseModel):
    answer: str
    latency_ms: float
    chars: int


# ---------------- Agent 懒加载（避免初始化失败拖垮健康检查） ----------------
_agent = None
_agent_lock = threading.Lock()


def get_agent():
    """首次调用时初始化 Agent；后续请求复用（含 InMemorySaver 多轮记忆）。"""
    global _agent
    if _agent is None:
        with _agent_lock:
            if _agent is None:
                from agent.react_agent import ReactAgent

                logger.info("[API]初始化 Agent …")
                _agent = ReactAgent()
    return _agent


def _warm_up_knowledge_base() -> None:
    """后台预热：向量库为空时把 data/ 下的资料自动入库（首次约 1~2 分钟）。"""
    try:
        from agent.tools.agent_tools import rag_service

        store = rag_service.vector_store
        if store.count() == 0:
            logger.info("[API]向量库为空，开始自动入库 …")
            store.load_document()
        logger.info("[API]知识库就绪：%s 个片段", store.count())
    except Exception:  # noqa: BLE001 - 预热失败不应阻止服务启动
        logger.exception("[API]知识库预热失败，/chat 仍可用，请检查配置")


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("[API]服务启动，接口文档见 /docs")
    threading.Thread(target=_warm_up_knowledge_base, name="kb-warmup", daemon=True).start()
    yield
    logger.info("[API]服务关闭")


# ---------------- 应用 ----------------
app = FastAPI(
    title="Learning Assistant API",
    description=(
        "私有知识库学习助手：RAG 检索 + Chroma + 本地 bge 嵌入 + Agent 工具编排，"
        "回答带 [S1] 引用，资料外问题明确拒答。"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """记录每个请求的耗时，并在响应头里返回（便于观察 /chat 延迟）。"""
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    logger.info("[API]%s %s -> %s (%.1fms)", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


@app.get("/", tags=["meta"], summary="服务信息")
def root():
    return {"service": "learning-assistant-api", "version": app.version, "docs": "/docs"}


@app.get("/health", tags=["meta"], summary="健康检查")
def health():
    return {"status": "ok", "time": time.strftime("%Y-%m-%d %H:%M:%S")}


@app.get("/kb/stats", tags=["knowledge"], summary="知识库统计")
def kb_stats():
    try:
        from agent.tools.agent_tools import rag_service

        store = rag_service.vector_store
        return {"documents": len(store.list_documents()), "chunks": store.count()}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"知识库未就绪：{exc}") from exc


@app.post("/chat", response_model=ChatResponse, tags=["chat"], summary="问答（一次性返回）")
def chat(req: ChatRequest):
    started = time.perf_counter()
    try:
        agent = get_agent()
        answer = "".join(agent.execute_stream(req.question, thread_id=req.session_id))
    except Exception as exc:  # noqa: BLE001
        logger.exception("[API]/chat 失败")
        raise HTTPException(status_code=503, detail=f"模型或知识库未就绪：{exc}") from exc

    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    logger.info("[API]/chat session=%s len=%s %.1fms", req.session_id, len(answer), latency_ms)
    return ChatResponse(answer=answer, latency_ms=latency_ms, chars=len(answer))


@app.post("/chat/stream", tags=["chat"], summary="问答（SSE 流式）")
def chat_stream(req: ChatRequest):
    def event_generator():
        try:
            agent = get_agent()
            for token in agent.execute_stream(req.question, thread_id=req.session_id):
                yield f"data: {json.dumps({'delta': token}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:  # noqa: BLE001
            logger.exception("[API]/chat/stream 失败")
            yield f"data: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000)
