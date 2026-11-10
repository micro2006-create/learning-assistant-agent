"""知识库：Chroma 向量库 + 中文切块 + MD5 去重 + 入库 / 检索。"""

import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model.factory import embed_model
from utils.config_handler import chroma_conf
from utils.file_handler import (
    get_file_documents,
    get_file_md5_hex,
    listdir_with_allowed_type,
    save_upload_bytes,
)
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


class VectorStoreService:
    """知识库服务：负责文件入库、去重与相似度检索。"""

    def __init__(self):
        self.data_path = get_abs_path(str(chroma_conf["data_path"]))
        self.md5_store_path = get_abs_path(str(chroma_conf["md5_hex_store"]))
        persist_directory = get_abs_path(str(chroma_conf["persist_directory"]))
        os.makedirs(self.data_path, exist_ok=True)
        os.makedirs(persist_directory, exist_ok=True)

        # cosine 空间：距离 0 表示完全一致，便于用相似度阈值做拒答
        self.vector_store = Chroma(
            collection_name=str(chroma_conf["collection_name"]),
            embedding_function=embed_model,
            persist_directory=persist_directory,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=int(chroma_conf["chunk_size"]),
            chunk_overlap=int(chroma_conf["chunk_overlap"]),
            separators=chroma_conf["separators"],
            length_function=len,
        )

    # ---------------- MD5 去重 ----------------
    def _known_md5(self) -> set[str]:
        if not os.path.exists(self.md5_store_path):
            return set()
        with open(self.md5_store_path, "r", encoding="utf-8") as file:
            return {line.strip() for line in file if line.strip()}

    def _save_md5(self, file_md5: str) -> None:
        with open(self.md5_store_path, "a", encoding="utf-8") as file:
            file.write(file_md5 + "\n")

    # ---------------- 入库 ----------------
    def _ingest_file(self, filepath: str, file_md5: str) -> bool:
        """解析 → 切块 → 向量化 → 写入；成功返回 True。"""
        try:
            documents = get_file_documents(filepath)
            if not documents:
                logger.warning("[入库]%s 没有可提取的文本（可能是扫描件），跳过", filepath)
                return False
            split_documents = self.spliter.split_documents(documents)
            if not split_documents:
                logger.warning("[入库]%s 切块后为空，跳过", filepath)
                return False
            self.vector_store.add_documents(split_documents)
            self._save_md5(file_md5)
            logger.info("[入库]%s 成功，共 %s 个片段", os.path.basename(filepath), len(split_documents))
            return True
        except Exception:
            logger.exception("[入库]%s 失败", filepath)
            return False

    def load_document(self) -> dict:
        """扫描知识库目录，把未入库的文件入库（按 MD5 去重）。"""
        known = self._known_md5()
        allowed = tuple(chroma_conf["allow_knowledge_file_type"])
        stats: dict[str, list[str]] = {"added": [], "skipped": [], "failed": []}

        for filepath in listdir_with_allowed_type(self.data_path, allowed):
            name = os.path.basename(filepath)
            try:
                file_md5 = get_file_md5_hex(filepath)
            except OSError:
                logger.exception("[入库]计算 MD5 失败: %s", filepath)
                stats["failed"].append(name)
                continue
            if file_md5 in known:
                stats["skipped"].append(name)
                continue
            if self._ingest_file(filepath, file_md5):
                known.add(file_md5)
                stats["added"].append(name)
            else:
                stats["failed"].append(name)
        return stats

    def add_upload(self, data: bytes, filename: str) -> dict:
        """保存上传文件并入库，返回 {status, filename}。"""
        filepath = save_upload_bytes(data, filename, self.data_path)
        name = os.path.basename(filepath)
        file_md5 = get_file_md5_hex(filepath)

        if file_md5 in self._known_md5():
            # 内容已入库：删除重复落盘的文件，保持知识库目录干净
            try:
                os.remove(filepath)
            except OSError:
                logger.warning("[上传]删除重复文件失败: %s", filepath)
            return {"status": "duplicate", "filename": name}

        status = "added" if self._ingest_file(filepath, file_md5) else "failed"
        return {"status": status, "filename": name}

    # ---------------- 检索 ----------------
    def similarity_search(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        """相似度检索，返回 [(文档, 余弦相似度)]，低于阈值的直接丢弃。"""
        top_k = int(k or chroma_conf["k"])
        try:
            results = self.vector_store.similarity_search_with_score(query, k=top_k)
        except Exception:
            logger.exception("[检索]向量检索失败: %s", query)
            return []

        threshold = float(chroma_conf["score_threshold"])
        hits = [(document, 1.0 - float(distance)) for document, distance in results]
        hits = [(document, score) for document, score in hits if score >= threshold]
        hits.sort(key=lambda item: item[1], reverse=True)
        logger.info("[检索]query=%s 命中 %s 条（阈值 %.2f）", query, len(hits), threshold)
        return hits

    def list_documents(self) -> list[dict]:
        """列出知识库目录中的文件及入库状态。"""
        known = self._known_md5()
        allowed = tuple(chroma_conf["allow_knowledge_file_type"])
        rows: list[dict] = []
        for filepath in listdir_with_allowed_type(self.data_path, allowed):
            name = os.path.basename(filepath)
            try:
                indexed = get_file_md5_hex(filepath) in known
            except OSError:
                indexed = False
            rows.append(
                {
                    "filename": name,
                    "size_kb": round(os.path.getsize(filepath) / 1024, 1),
                    "indexed": indexed,
                }
            )
        return rows

    def count(self) -> int:
        """已入库的向量片段总数。"""
        try:
            return int(self.vector_store._collection.count())
        except Exception:
            return 0
