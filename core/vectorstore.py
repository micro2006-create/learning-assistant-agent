"""Chroma 向量库封装。

- 使用 chromadb 官方 SDK，自行传入 embedding，不依赖默认 ONNX 模型；
- 集合元数据记录嵌入模型指纹，换模型时可检测并要求重建；
- 所有写入/删除都按 doc_id 幂等，便于失败回滚。
"""

from __future__ import annotations

import threading
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from core.config import settings
from core.factory import embedding_fingerprint
from core.models import Chunk, RetrievedChunk
from utils.logger import get_logger

log = get_logger(__name__)

_client: chromadb.ClientAPI | None = None
_collection: Any = None
# 可重入锁：get_collection() 持有锁时会再次进入 get_client()
_lock = threading.RLock()

# 余弦距离转相似度
def _to_similarity(distance: float) -> float:
    return max(0.0, min(1.0, 1.0 - float(distance)))


def get_client() -> "chromadb.ClientAPI":
    """获取持久化 Chroma 客户端（进程内单例）。"""
    global _client
    with _lock:
        if _client is None:
            settings.chroma_dir.mkdir(parents=True, exist_ok=True)
            _client = chromadb.PersistentClient(
                path=str(settings.chroma_dir),
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
            )
            log.info("Chroma 客户端初始化完成: %s", settings.chroma_dir)
        return _client


def get_collection() -> Any:
    """获取（或创建）知识库集合，元数据写入嵌入模型指纹。"""
    global _collection
    with _lock:
        if _collection is not None:
            return _collection
        client = get_client()
        fingerprint = embedding_fingerprint()
        try:
            # chromadb >= 1.0 推荐 configuration 写法
            _collection = client.get_or_create_collection(
                name=settings.collection_name,
                configuration={"hnsw": {"space": "cosine"}},
                metadata={"embedding_fingerprint": fingerprint},
                embedding_function=None,
            )
        except TypeError:
            # 兼容 chromadb 0.5.x
            _collection = client.get_or_create_collection(
                name=settings.collection_name,
                metadata={"hnsw:space": "cosine", "embedding_fingerprint": fingerprint},
                embedding_function=None,
            )
        log.info(
            "向量集合就绪: name=%s count=%s fingerprint=%s",
            settings.collection_name,
            _collection.count(),
            fingerprint,
        )
        return _collection


def check_fingerprint() -> tuple[bool, str]:
    """校验集合中的嵌入模型指纹与当前配置是否一致。"""
    collection = get_collection()
    metadata = collection.metadata or {}
    stored = str(metadata.get("embedding_fingerprint", "unknown"))
    current = embedding_fingerprint()
    if stored in ("unknown", "", "None"):
        return True, "集合尚未记录嵌入模型指纹（首次使用可忽略）"
    if stored != current:
        return False, f"嵌入模型已变更：集合={stored} 当前={current}，请执行 python -m scripts.reindex 重建向量库。"
    return True, f"嵌入模型指纹一致：{current}"


def add_chunks(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    """批量写入（upsert 幂等）。"""
    if not chunks:
        return
    if len(chunks) != len(embeddings):
        raise ValueError(f"切块数与向量数不一致: {len(chunks)} != {len(embeddings)}")
    collection = get_collection()
    collection.upsert(
        ids=[chunk.chunk_id for chunk in chunks],
        embeddings=embeddings,
        documents=[chunk.text for chunk in chunks],
        metadatas=[
            {
                "doc_id": chunk.doc_id,
                "filename": chunk.filename,
                "page": int(chunk.page or 0),
                "chunk_index": int(chunk.chunk_index),
            }
            for chunk in chunks
        ],
    )
    log.info("向量写入完成: chunks=%s total=%s", len(chunks), collection.count())


def query(
    query_embedding: list[float],
    k: int,
    doc_ids: list[str] | None = None,
) -> list[RetrievedChunk]:
    """向量检索，返回按相似度降序的候选块。"""
    collection = get_collection()
    if collection.count() == 0:
        return []
    where: dict[str, Any] | None = None
    if doc_ids:
        where = {"doc_id": {"$in": doc_ids}}

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, collection.count()),
        where=where,
        include=["documents", "metadatas", "distances", "embeddings"],
    )

    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    embeddings = (result.get("embeddings") or [[]])[0]
    if hasattr(embeddings, "tolist"):  # numpy 兼容
        embeddings = embeddings.tolist()

    chunks: list[RetrievedChunk] = []
    for index, chunk_id in enumerate(ids):
        metadata = metadatas[index] or {}
        page = int(metadata.get("page", 0))
        vector = embeddings[index] if index < len(embeddings) else None
        if hasattr(vector, "tolist"):  # numpy 兼容
            vector = vector.tolist()
        chunks.append(
            RetrievedChunk(
                chunk_id=str(chunk_id),
                doc_id=str(metadata.get("doc_id", "")),
                filename=str(metadata.get("filename", "")),
                text=str(documents[index] or ""),
                page=page or None,
                chunk_index=int(metadata.get("chunk_index", 0)),
                score=_to_similarity(distances[index]),
                embedding=vector,
            )
        )
    return chunks


def delete_by_doc(doc_id: str) -> None:
    """删除某个文档的全部向量（回滚 / 重建用）。"""
    collection = get_collection()
    collection.delete(where={"doc_id": doc_id})
    log.info("已删除文档向量: doc_id=%s", doc_id)


def count() -> int:
    return int(get_collection().count())


def update_fingerprint() -> None:
    """重建后刷新集合中的嵌入模型指纹。"""
    collection = get_collection()
    metadata = dict(collection.metadata or {})
    metadata["embedding_fingerprint"] = embedding_fingerprint()
    collection.modify(metadata=metadata)
    log.info("向量集合指纹已更新: %s", metadata["embedding_fingerprint"])



def reset_collection() -> None:
    """清空整个集合（重建脚本用，需谨慎）。"""
    global _collection
    client = get_client()
    try:
        client.delete_collection(settings.collection_name)
    except Exception:
        log.warning("集合不存在，跳过删除: %s", settings.collection_name)
    _collection = None
