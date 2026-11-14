"""答案级评测（stage=answer）：调用真实 ReactAgent 流式作答，统计引用与延迟指标。

设计要点：
- 为不改动生产 ``chroma_db``，本阶段把 ``rag_service.vector_store`` 在进程内临时替换成
  一份「内存 Chroma 索引」，其切块与检索参数固定为生产基线（800/150、k=4、阈值 0.3），
  嵌入模型仍是线上同一个本地 bge，因此被测 Agent 的检索行为与线上一致，但不会写盘；
- 抽样固定随机种子（config.RANDOM_SEED），20 条库内（5 类各 4 条）+ 10 条库外；
- 单条问题有超时上限，异常/超时记为 error 并继续，不中断整轮评测。

指标：
- citation_presence_rate：库内答案中出现至少一个 [Sn] 引用的比例；
- citation_support_rate：库内答案引用的来源片段中，与金标区间重叠成立的比例（引用支撑正确率）；
- out_refusal_rate：库外问题被明确拒答的比例（库外拒答率）；
- in_false_refusal_rate：库内问题被误拒答的比例；
- first_token_p50_ms / total_p50_ms：首 token 与总响应延迟的中位数（毫秒）。
"""

from __future__ import annotations

import os
import random
import re
import time
from dataclasses import dataclass, field

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from evaluation.config import (
    ANSWER_IN_CORPUS_N,
    ANSWER_OUT_CORPUS_N,
    ANSWER_TIMEOUT_S,
    BASELINE,
    DATA_DIR,
    RANDOM_SEED,
)
from evaluation.corpus import Chunk, CorpusFile, build_chunks
from evaluation.dataset import IN_CORPUS_TYPES, QueryItem
from evaluation.metrics import chunk_supports, percentile
from utils.logger_handler import logger

CITATION_PATTERN = re.compile(r"\[S(\d+)\]")
HEADING_PATTERN = re.compile(r"【([^】]{2,40})】")
REFUSAL_PATTERN = re.compile(
    r"知识库中(?:没有|未)找到|知识库中(?:没有|未)|没有找到(?:与.{0,12})?相关|"
    r"资料(?:中|里)(?:没有|未)|没有相关(?:信息|内容|资料)|资料不足|无法(?:回答|从知识库)"
)


@dataclass
class AnswerRecord:
    """单条答案的评测记录。"""

    id: str
    query: str
    type: str
    expect: str
    answer: str = ""
    first_token_ms: float = 0.0
    total_ms: float = 0.0
    citation_labels: list[str] = field(default_factory=list)
    citation_supported: list[bool] = field(default_factory=list)
    citation_attribution: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    refused: bool = False
    error: str = ""


class EvalVectorStore:
    """进程内评测用向量库：接口对齐 VectorStoreService，检索口径与生产配置一致。

    仅在「生产索引尚未重建/与当前语料不一致」时作为兜底使用，保证答案级评测可独立运行。
    """

    def __init__(self, documents: list[Document], embed_model, chunks: list[Chunk], config: dict):
        self.client = chromadb.EphemeralClient()
        self.vector_store = Chroma(
            client=self.client,
            collection_name="evaluation_ephemeral",
            embedding_function=embed_model,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.vector_store.add_documents(documents)
        self.k = int(config["k"])
        self.threshold = float(config["threshold"])
        self.chunks = chunks

    def similarity_search(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        """余弦检索并按下限阈值过滤（与 raq/vector_store.py 的 similarity_search 等价）。"""
        top_k = int(k or self.k)
        try:
            results = self.vector_store.similarity_search_with_score(query, k=top_k)
        except Exception:
            logger.exception("[答案评测]临时向量检索失败: %s", query)
            return []
        hits = [(document, 1.0 - float(distance)) for document, distance in results]
        hits = [(document, score) for document, score in hits if score >= self.threshold]
        hits.sort(key=lambda item: item[1], reverse=True)
        return hits

    def count(self) -> int:
        """片段总数。"""
        try:
            return int(self.vector_store._collection.count())
        except Exception:
            return len(self.chunks)

    def list_documents(self) -> list[dict]:
        """知识库文档列表（Agent 调用 list_documents 工具时兜底）。"""
        rows: dict[str, dict] = {}
        for chunk in self.chunks:
            path = os.path.join(DATA_DIR, chunk.doc)
            rows.setdefault(chunk.doc, {"filename": chunk.doc, "size_kb": round(os.path.getsize(path) / 1024, 1), "indexed": True})
        return list(rows.values())


def _doc_texts(corpus: list[CorpusFile]) -> dict[str, list[tuple[int, str]]]:
    """建立「文件名 → [(页码, 文本)]」索引，用于把来源 quote 反查回字符区间。"""
    mapping: dict[str, list[tuple[int, str]]] = {}
    for corpus_file in corpus:
        mapping[corpus_file.name] = [
            (int((doc.metadata or {}).get("page", 0) or 0), doc.page_content) for doc in corpus_file.documents
        ]
    return mapping


def _section_index(mapping: dict[str, list[tuple[int, str]]]) -> dict[str, list[tuple[str, int, int]]]:
    """按【标题】缓存每份 txt 文档的章节区间，用于引用归因。"""
    index: dict[str, list[tuple[str, int, int]]] = {}
    for filename, pages in mapping.items():
        texts = [text for page, text in pages if page == 0]
        if not texts:
            continue
        text = texts[0]
        marks = list(HEADING_PATTERN.finditer(text))
        sections: list[tuple[str, int, int]] = []
        for position, mark in enumerate(marks):
            end = marks[position + 1].start() if position + 1 < len(marks) else len(text)
            sections.append((mark.group(1), mark.end(), end))
        index[filename] = sections
    return index


def _locate_quote(mapping: dict[str, list[tuple[int, str]]], filename: str, quote: str) -> tuple[int, int, int] | None:
    """在源文档中定位引用片段，返回 (页码, 起始字符, 结束字符)。"""
    for page, text in mapping.get(filename, []):
        for candidate in (quote, quote[:120], quote[:60]):
            if not candidate:
                continue
            position = text.find(candidate)
            if position >= 0:
                return page, position, position + len(candidate)
    return None


def _production_config() -> dict:
    """读取当前线上 config/chroma.yml 的切块与检索参数（重建后即为最优配置）。"""
    from utils.config_handler import chroma_conf

    return {
        "chunk_size": int(chroma_conf["chunk_size"]),
        "chunk_overlap": int(chroma_conf["chunk_overlap"]),
        "k": int(chroma_conf["k"]),
        "threshold": float(chroma_conf["score_threshold"]),
    }


def _install_eval_store(corpus: list[CorpusFile], embed_model, config: dict) -> tuple[EvalVectorStore, list[Chunk]]:
    """构建内存索引（与线上同参数），供生产索引不可用时兜底。"""
    chunks = build_chunks(corpus, int(config["chunk_size"]), int(config["chunk_overlap"]))
    documents = [
        Document(
            page_content=chunk.text,
            metadata={
                "source": os.path.join(DATA_DIR, chunk.doc),
                "page": chunk.page,
                "start_index": chunk.start,
            },
        )
        for chunk in chunks
    ]
    return EvalVectorStore(documents, embed_model, chunks, config), chunks


def sample_queries(queries: list[QueryItem]) -> list[QueryItem]:
    """固定种子分层抽样：库内每类取 4 条，库外取 10 条。"""
    rng = random.Random(RANDOM_SEED)
    in_items = [item for item in queries if not item.is_refuse]
    out_items = [item for item in queries if item.is_refuse]
    sampled: list[QueryItem] = []
    for query_type in IN_CORPUS_TYPES:
        pool = [item for item in in_items if item.type == query_type]
        sampled.extend(rng.sample(pool, min(ANSWER_IN_CORPUS_N // len(IN_CORPUS_TYPES), len(pool))))
    sampled.extend(rng.sample(out_items, min(ANSWER_OUT_CORPUS_N, len(out_items))))
    return sampled


def _detect_refusal(answer: str) -> bool:
    """判断答案是否为明确拒答（只看前 120 字，避免答案正文里的否定句误伤）。"""
    return bool(REFUSAL_PATTERN.search(answer[:120]))


def _run_one(agent, item: QueryItem, mapping: dict[str, list[tuple[int, str]]]) -> AnswerRecord:
    """执行单条问答并计算延迟/引用指标，异常统一转为 error 记录。"""
    from agent.tools.agent_tools import rag_service

    record = AnswerRecord(id=item.id, query=item.query, type=item.type, expect=item.expect)
    rag_service.reset_sources()
    started = time.perf_counter()
    first_token_at: float | None = None
    parts: list[str] = []
    try:
        for token in agent.execute_stream(item.query, thread_id=f"eval-{item.id}"):
            if first_token_at is None:
                first_token_at = time.perf_counter()
            parts.append(token)
            if time.perf_counter() - started > ANSWER_TIMEOUT_S:
                raise TimeoutError(f"超过 {ANSWER_TIMEOUT_S:.0f}s 未完成")
        record.total_ms = round((time.perf_counter() - started) * 1000, 1)
        record.first_token_ms = (
            round((first_token_at - started) * 1000, 1) if first_token_at is not None else record.total_ms
        )
        record.answer = "".join(parts).strip()
        record.refused = _detect_refusal(record.answer)

        sources = {source["label"]: source for source in rag_service.get_sources()}
        record.sources = [
            {
                "label": str(source.get("label", "")),
                "filename": str(source.get("filename", "")),
                "page": source.get("page"),
                "score": source.get("score"),
                "quote": str(source.get("quote", ""))[:160],
            }
            for source in rag_service.get_sources()
        ]
        labels: list[str] = []
        for label in CITATION_PATTERN.findall(record.answer):
            full_label = f"S{label}"
            if full_label in labels:
                continue
            labels.append(full_label)
        record.citation_labels = labels
        for label in labels:
            source = sources.get(label)
            if not source:
                record.citation_supported.append(False)
                continue
            position = _locate_quote(mapping, str(source.get("filename", "")), str(source.get("quote", "")))
            if position is None:
                record.citation_supported.append(False)
                continue
            page, start, end = position
            chunk = Chunk(doc=str(source.get("filename", "")), page=page, text=str(source.get("quote", "")), start=start, end=end)
            record.citation_supported.append(any(chunk_supports(chunk, span) for span in item.gold_spans))
    except Exception as exc:  # 单条失败不影响整轮
        record.total_ms = round((time.perf_counter() - started) * 1000, 1)
        record.error = f"{type(exc).__name__}: {exc}"
        logger.warning("[答案评测]%s 失败：%s", item.id, record.error)
    return record


def run_answer_stage(queries: list[QueryItem], corpus: list[CorpusFile]) -> dict:
    """执行答案级评测，返回指标与逐条明细。

    优先直接使用**生产向量库**（重建后即最优配置的索引），这样答案级指标与检索/消融结果
    来自同一套生产配置；若生产索引为空或与 data/ 语料不匹配（例如尚未重建），则用同参数的
    进程内临时索引兜底，保证评测可独立跑通。
    """
    from agent.react_agent import ReactAgent
    from agent.tools.agent_tools import rag_service
    from model.factory import embed_model

    sampled = sample_queries(queries)
    mapping = _doc_texts(corpus)
    config = _production_config()
    expected_chunks = build_chunks(corpus, int(config["chunk_size"]), int(config["chunk_overlap"]))
    actual_chunks = rag_service.vector_store.count()
    backend = "production"
    original_store = rag_service.vector_store
    if actual_chunks <= 0 or abs(actual_chunks - len(expected_chunks)) > 2:
        logger.info(
            "[答案评测]生产索引片段数 %s 与语料期望 %s 不一致，改用同参数临时索引",
            actual_chunks,
            len(expected_chunks),
        )
        eval_store, _ = _install_eval_store(corpus, embed_model, config)
        rag_service.vector_store = eval_store
        backend = "ephemeral"
        actual_chunks = eval_store.count()
    logger.info(
        "[答案评测]检索后端=%s，配置=%s，片段数=%s，开始逐条调用 ReactAgent，共 %s 条",
        backend,
        config,
        actual_chunks,
        len(sampled),
    )
    started = time.time()
    records: list[AnswerRecord] = []
    try:
        agent = ReactAgent()
        for position, item in enumerate(sampled, start=1):
            record = _run_one(agent, item, mapping)
            records.append(record)
            logger.info(
                "[答案评测]%s/%s %s 完成：%.0fms，引用 %s 个%s",
                position,
                len(sampled),
                item.id,
                record.total_ms,
                len(record.citation_labels),
                "（error）" if record.error else "",
            )
    finally:
        rag_service.vector_store = original_store

    in_records = [record for record in records if record.expect == "answer" and not record.error]
    out_records = [record for record in records if record.expect == "refuse" and not record.error]
    errors = [record for record in records if record.error]

    # 引用归因：把「未支撑」的引用进一步分成 同章节 / 同文档异章节 / 异文档，
    # 用于解释 citation_support_rate 为什么偏低（模型会给多点结论附带多条来源）。
    sections = _section_index(mapping)
    item_by_id = {item.id: item for item in queries}
    for record in in_records:
        item = item_by_id[record.id]
        gold_docs = {span.doc for span in item.gold_spans}
        gold_sections: set[tuple[str, str]] = set()
        for span in item.gold_spans:
            for title, start, end in sections.get(span.doc, []):
                if str(span.start).isdigit() and span.start < end and span.end > start:
                    gold_sections.add((span.doc, title))
        source_by_label = {source["label"]: source for source in record.sources}
        for label, supported in zip(record.citation_labels, record.citation_supported):
            if supported:
                record.citation_attribution.append("supported")
                continue
            source = source_by_label.get(label)
            if not source:
                record.citation_attribution.append("other_doc")
                continue
            filename = str(source.get("filename", ""))
            position = _locate_quote(mapping, filename, str(source.get("quote", "")))
            if position is None or filename not in gold_docs:
                record.citation_attribution.append("other_doc")
                continue
            page, start, end = position
            hit_sections = {
                (filename, title) for title, sec_start, sec_end in sections.get(filename, []) if start < sec_end and end > sec_start
            }
            record.citation_attribution.append("same_section" if hit_sections & gold_sections else "same_doc")

    citations_total = sum(len(record.citation_labels) for record in in_records)
    citations_supported = sum(sum(1 for flag in record.citation_supported if flag) for record in in_records)
    attribution_counts = {"supported": 0, "same_section": 0, "same_doc": 0, "other_doc": 0}
    for record in in_records:
        for attribution in record.citation_attribution:
            attribution_counts[attribution] = attribution_counts.get(attribution, 0) + 1
    doc_match = attribution_counts["supported"] + attribution_counts["same_section"] + attribution_counts["same_doc"]
    cited_answers = sum(1 for record in in_records if record.citation_labels)
    refused_out = sum(1 for record in out_records if record.refused)
    refused_in = sum(1 for record in in_records if record.refused)
    supported_answers = sum(1 for record in in_records if any(record.citation_supported))

    latencies = [record for record in records if not record.error]
    metrics = {
        "n_answer_sampled": len(records),
        "n_answer_in": sum(1 for record in records if record.expect == "answer"),
        "n_answer_out": sum(1 for record in records if record.expect == "refuse"),
        "n_answer_ok": len(latencies),
        "n_answer_error": len(errors),
        "retrieval_backend": backend,
        "retrieval_config": config,
        "production_chunks": actual_chunks,
        "citation_presence_rate": round(cited_answers / len(in_records), 6) if in_records else 0.0,
        "citation_support_rate": round(citations_supported / citations_total, 6) if citations_total else 0.0,
        "citation_answer_support_rate": round(supported_answers / len(in_records), 6) if in_records else 0.0,
        "citation_doc_match_rate": round(doc_match / citations_total, 6) if citations_total else 0.0,
        "citation_attribution": attribution_counts,
        "out_refusal_rate": round(refused_out / len(out_records), 6) if out_records else 0.0,
        "in_false_refusal_rate": round(refused_in / len(in_records), 6) if in_records else 0.0,
        "citations_total": citations_total,
        "citations_supported": citations_supported,
        "first_token_p50_ms": round(percentile([record.first_token_ms for record in latencies], 50), 1),
        "total_p50_ms": round(percentile([record.total_ms for record in latencies], 50), 1),
        "first_token_p90_ms": round(percentile([record.first_token_ms for record in latencies], 90), 1),
        "total_p90_ms": round(percentile([record.total_ms for record in latencies], 90), 1),
        "duration_s": round(time.time() - started, 1),
    }
    details = [
        {
            "id": record.id,
            "query": record.query,
            "type": record.type,
            "expect": record.expect,
            "answer": record.answer,
            "refused": record.refused,
            "first_token_ms": record.first_token_ms,
            "total_ms": record.total_ms,
            "citation_labels": record.citation_labels,
            "citation_supported": record.citation_supported,
            "citation_attribution": record.citation_attribution,
            "citations": [
                {"label": label, "supported": supported, "attribution": attribution}
                for label, supported, attribution in zip(
                    record.citation_labels, record.citation_supported, record.citation_attribution
                )
            ],
            "sources": record.sources,
            "error": record.error,
        }
        for record in records
    ]
    return {"metrics": metrics, "details": details}
