"""语料加载与切块：把 data/ 下的 txt/pdf 解析成带「文档名 + 页码 + 字符区间」的 chunk。

设计要点：
- 直接复用线上 ``utils.file_handler`` 的解析逻辑，保证评测语料与生产入库口径一致；
- 切块使用与线上相同的 ``RecursiveCharacterTextSplitter`` 参数（separators 来自 config/chroma.yml），
  并开启 ``add_start_index``，从而得到每个 chunk 在源文档内的字符区间；
- 金标按源文件字符区间标注，因此切换 chunk_size 时无需重新标注，直接按区间重叠重新映射。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from evaluation.config import ALLOWED_SUFFIX, DATA_DIR, SEPARATORS
from utils.file_handler import get_file_documents
from utils.logger_handler import logger


@dataclass(frozen=True)
class CorpusFile:
    """一份语料文件：name 为文件名，documents 为解析后的按页 Document 列表。"""

    name: str
    documents: list[Document]
    chars: int


@dataclass(frozen=True)
class Chunk:
    """一个可检索片段及其在源文件中的字符区间（txt 为全文偏移，pdf 为页内偏移）。"""

    doc: str
    page: int
    text: str
    start: int
    end: int

    @property
    def uid(self) -> str:
        """片段唯一标识（doc/page/区间）。"""
        return f"{self.doc}#p{self.page}@{self.start}-{self.end}"

    @property
    def length(self) -> int:
        return self.end - self.start


def load_corpus() -> list[CorpusFile]:
    """读取 data/ 下允许类型的全部文件；跳过空文本与不支持的格式。"""
    corpus: list[CorpusFile] = []
    if not os.path.isdir(DATA_DIR):
        logger.error("[评测语料]目录不存在: %s", DATA_DIR)
        return corpus
    for name in sorted(os.listdir(DATA_DIR)):
        path = os.path.join(DATA_DIR, name)
        if not os.path.isfile(path) or not name.lower().endswith(ALLOWED_SUFFIX):
            continue
        documents = get_file_documents(path)
        chars = sum(len(doc.page_content) for doc in documents)
        if not documents or chars == 0:
            logger.warning("[评测语料]跳过无文本文件: %s", name)
            continue
        corpus.append(CorpusFile(name=name, documents=documents, chars=chars))
    return corpus


def build_chunks(
    corpus: list[CorpusFile],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """按指定切块参数把语料切成带字符区间的 chunk 列表。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        length_function=len,
        add_start_index=True,
    )
    chunks: list[Chunk] = []
    for corpus_file in corpus:
        for document in corpus_file.documents:
            metadata = document.metadata or {}
            page = int(metadata.get("page", 0) or 0)
            for piece in splitter.split_documents([document]):
                text = piece.page_content
                if not text.strip():
                    continue
                start = int((piece.metadata or {}).get("start_index", 0) or 0)
                chunks.append(
                    Chunk(
                        doc=corpus_file.name,
                        page=page,
                        text=text,
                        start=start,
                        end=start + len(text),
                    )
                )
    return chunks


def corpus_stats(corpus: list[CorpusFile], chunks: list[Chunk]) -> dict:
    """汇总语料规模：文档数、原始字符数、chunk 数、平均 chunk 长度。"""
    avg_len = round(sum(chunk.length for chunk in chunks) / len(chunks), 1) if chunks else 0.0
    return {
        "corpus_docs": len(corpus),
        "corpus_chars": sum(item.chars for item in corpus),
        "corpus_chunks": len(chunks),
        "corpus_chunk_avg_chars": avg_len,
        "corpus_doc_names": [item.name for item in corpus],
    }
