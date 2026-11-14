"""内存向量索引：用 numpy 余弦相似度复刻线上「向量化 → cosine 检索 → 阈值过滤」流程。

优点：评测时无需改动生产 Chroma 库，且切块参数可自由切换、结果可复现（纯 CPU/numpy）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from evaluation.config import EMBED_BATCH_SIZE
from evaluation.corpus import Chunk
from utils.logger_handler import logger


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """逐行 L2 归一化，归一化后内积即为余弦相似度。"""
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def embed_chunks(chunks: list[Chunk], embed_model) -> np.ndarray:
    """批量向量化 chunk（与生产一致：使用 embed_documents）。"""
    vectors: list[list[float]] = []
    texts = [chunk.text for chunk in chunks]
    for begin in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[begin : begin + EMBED_BATCH_SIZE]
        vectors.extend(embed_model.embed_documents(batch))
        logger.info("[索引]已向量化 %s/%s 个片段", min(begin + EMBED_BATCH_SIZE, len(texts)), len(texts))
    return _normalize(np.asarray(vectors, dtype=np.float32))


def embed_queries(texts: list[str], embed_model) -> np.ndarray:
    """逐条向量化查询（与生产一致：使用 embed_query，走 query 侧编码）。"""
    vectors = [embed_model.embed_query(text) for text in texts]
    return _normalize(np.asarray(vectors, dtype=np.float32))


@dataclass
class MemoryIndex:
    """一个配置下的内存索引：chunk 列表 + 归一化向量矩阵。"""

    chunks: list[Chunk]
    vectors: np.ndarray

    @classmethod
    def build(cls, chunks: list[Chunk], embed_model) -> "MemoryIndex":
        return cls(chunks=chunks, vectors=embed_chunks(chunks, embed_model))

    def search(self, query_vector: np.ndarray, k: int, threshold: float) -> list[tuple[Chunk, float]]:
        """余弦相似度 top-k 检索，低于阈值的结果丢弃（与线上 similarity_search 等价）。"""
        if not self.chunks or query_vector.size == 0:
            return []
        scores = self.vectors @ query_vector.astype(np.float32)
        top_k = min(int(k), len(self.chunks))
        # 取前 top_k 个（argpartition 后仍需排序，保证名次稳定）
        if top_k < len(scores):
            order = np.argpartition(-scores, top_k - 1)[:top_k]
        else:
            order = np.arange(len(scores))
        order = order[np.argsort(-scores[order], kind="stable")]
        hits: list[tuple[Chunk, float]] = []
        for index in order:
            score = float(scores[index])
            if score < threshold:
                continue
            hits.append((self.chunks[int(index)], round(score, 6)))
        return hits
