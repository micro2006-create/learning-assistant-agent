"""RAG 检索服务：从知识库召回片段，格式化成带 [S1] 编号的参考资料。"""

import os

from rag.vector_store import VectorStoreService
from utils.logger_handler import logger


class RagService:
    """把检索结果整理成带编号的参考资料，供 Agent 基于资料作答并引用。"""

    def __init__(self):
        self.vector_store = VectorStoreService()
        self._sources: list[dict] = []

    def reset_sources(self) -> None:
        """每轮提问开始时清空来源记录（页面用它展示引用卡片）。"""
        self._sources = []

    def get_sources(self) -> list[dict]:
        return list(self._sources)

    def build_context(self, hits: list[tuple]) -> str:
        """把检索结果格式化成带 [S1] 编号的参考资料，同时记录本轮来源。"""
        start = len(self._sources)
        blocks: list[str] = []
        for index, (document, score) in enumerate(hits, start=1):
            label = f"S{start + index}"
            metadata = document.metadata or {}
            filename = os.path.basename(str(metadata.get("source", "未知文件")))
            page = int(metadata.get("page", 0) or 0)
            location = f"《{filename}》" + (f" 第{page}页" if page else "")
            blocks.append(f"[{label}] {location}（相似度 {score:.2f}）\n{document.page_content}")
            self._sources.append(
                {
                    "label": label,
                    "filename": filename,
                    "page": page or None,
                    "score": round(float(score), 3),
                    "quote": str(document.page_content)[:300],
                }
            )
        return "\n\n".join(blocks)

    def search(self, query: str, k: int | None = None) -> str:
        """检索并返回带编号的参考资料；知识库无相关内容时明确告知（Agent 据此拒答）。"""
        hits = self.vector_store.similarity_search(query, k=k)
        if not hits:
            logger.info("[RAG]未检索到相关内容: %s", query)
            return "知识库中没有找到与这个问题相关的内容。"
        return self.build_context(hits)
