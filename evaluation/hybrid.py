"""字面检索 / 混合检索对照实验（可选加分项）。

目的：回答一个常见面试问题——「为什么最终只用向量检索，有没有试过 BM25 混合检索？」
做法：
- 在最优切块配置上构建字符 bigram BM25 倒排索引（中文无需分词，bigram 即可覆盖术语匹配）；
- 与向量检索结果做 RRF（Reciprocal Rank Fusion，常数 60）融合；
- 在同一金标、同一 k=4 口径下比较 Recall / nDCG / MRR 与「检索耗时 P50」；
- 是否采用只看数据：若 Recall@4 提升不足 1pp 或延迟明显上升，则如实记录「未采用」。

该对照实验只做离线评估，不改变生产检索链路，也不影响 retrieval 阶段的主指标。
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict

from evaluation.config import EVAL_CUTOFF_K
from evaluation.index import MemoryIndex
from evaluation.metrics import (
    aggregate,
    count_relevant_chunks,
    evaluate_answered,
    percentile,
    refusal_metrics,
)

# 去掉空白与中英文标点后再切 bigram，避免标点污染词表
_PUNCT_PATTERN = re.compile(
    r"[\s，。！？；：、“”‘’（）《》〈〉【】…—\-·,.!?;:()\[\]{}<>/\\|@#$%^&*+=~`\"'　]+"
)
_ASCII_WORD = re.compile(r"[a-z0-9_]{2,}")
RRF_K = 60


def _bigrams(text: str) -> list[str]:
    """字符 bigram + ASCII 词：中文 BM25 的常用免分词方案。"""
    clean = _PUNCT_PATTERN.sub("", text.lower())
    terms = [clean[index : index + 2] for index in range(max(0, len(clean) - 1))]
    terms.extend(_ASCII_WORD.findall(text.lower()))
    return terms


class BM25Index:
    """字符 bigram BM25 倒排索引（无第三方依赖，纯 Python + 倒排表）。"""

    def __init__(self, chunks, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n_docs = len(chunks)
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        lengths: list[int] = []
        for doc_index, chunk in enumerate(chunks):
            terms = _bigrams(chunk.text)
            lengths.append(len(terms))
            for term, count in Counter(terms).items():
                self.postings[term][doc_index] = count
        self.avg_len = (sum(lengths) / self.n_docs) if self.n_docs else 1.0
        self.lengths = lengths
        self.idf: dict[str, float] = {}
        for term, posting in self.postings.items():
            df = len(posting)
            self.idf[term] = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_n: int) -> list[tuple[int, float]]:
        """返回 (chunk 下标, BM25 分数) 的降序列表。"""
        terms = Counter(_bigrams(query))
        scores: dict[int, float] = defaultdict(float)
        for term, query_tf in terms.items():
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = self.idf[term]
            for doc_index, tf in posting.items():
                norm = tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * self.lengths[doc_index] / self.avg_len)
                )
                scores[doc_index] += idf * norm * query_tf
        if not scores:
            return []
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_n]
        return [(int(doc_index), float(score)) for doc_index, score in ordered]


def _rrf_fuse(
    vector_hits: list[tuple],
    bm25_hits: list[tuple[int, float]],
    chunks,
    top_n: int,
) -> list[tuple]:
    """RRF 融合向量检索与 BM25 结果，返回 [(Chunk, 融合分)]。"""
    fused: dict[int, float] = defaultdict(float)
    chunk_to_index = {id(chunk): index for index, chunk in enumerate(chunks)}
    for rank, (chunk, _score) in enumerate(vector_hits, start=1):
        fused[chunk_to_index[id(chunk)]] += 1.0 / (RRF_K + rank)
    for rank, (doc_index, _score) in enumerate(bm25_hits, start=1):
        fused[doc_index] += 1.0 / (RRF_K + rank)
    ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_n]
    return [(chunks[doc_index], round(score, 6)) for doc_index, score in ordered]


def run_hybrid_trial(
    chunks,
    index: MemoryIndex,
    queries,
    query_vectors,
    k: int,
    threshold: float,
) -> dict:
    """在同一金标上比较「纯向量」与「向量 + 字符 bigram BM25 RRF 混合」的检索效果与耗时。"""
    bm25 = BM25Index(chunks)
    vector_evals = []
    hybrid_evals = []
    out_vector: list[int] = []
    out_hybrid: list[int] = []
    vector_times: list[float] = []
    hybrid_times: list[float] = []
    in_items = 0

    for position, item in enumerate(queries):
        vector_started = time.perf_counter()
        vector_hits = index.search(query_vectors[position], k=k, threshold=threshold)
        vector_times.append((time.perf_counter() - vector_started) * 1000)

        hybrid_started = time.perf_counter()
        bm25_hits = bm25.search(item.query, top_n=k * 2)
        # 只对通过相似度阈值的向量候选做融合：保持拒答行为与纯向量配置一致
        candidates = index.search(query_vectors[position], k=k * 2, threshold=threshold)
        hybrid_hits = _rrf_fuse(candidates, bm25_hits, chunks, top_n=k) if candidates else []
        hybrid_times.append((time.perf_counter() - hybrid_started) * 1000)

        if item.is_refuse:
            out_vector.append(len(vector_hits))
            out_hybrid.append(len(hybrid_hits))
            continue
        in_items += 1
        n_relevant_all = count_relevant_chunks(chunks, item.gold_spans)
        vector_evals.append(evaluate_answered(item, vector_hits, EVAL_CUTOFF_K, n_relevant_all))
        hybrid_evals.append(evaluate_answered(item, hybrid_hits, EVAL_CUTOFF_K, n_relevant_all))

    vector_metrics = aggregate(vector_evals)
    hybrid_metrics = aggregate(hybrid_evals)
    vector_refusal = refusal_metrics(vector_evals, out_vector)
    hybrid_refusal = refusal_metrics(hybrid_evals, out_hybrid)
    recall_delta_pp = (hybrid_metrics["recall"] - vector_metrics["recall"]) * 100
    ndcg_delta_pp = (hybrid_metrics["ndcg"] - vector_metrics["ndcg"]) * 100
    mrr_delta = hybrid_metrics["mrr"] - vector_metrics["mrr"]
    latency_vector = percentile(vector_times, 50)
    latency_hybrid = percentile(hybrid_times, 50)
    latency_delta = latency_hybrid - latency_vector
    adopted = bool(recall_delta_pp >= 1.0 and latency_delta <= 10.0)
    if adopted:
        verdict = "Recall@4 提升达到 1pp 门槛且延迟可控，列入后续采用候选。"
    elif recall_delta_pp < 0:
        verdict = (
            f"混合检索让 nDCG@{EVAL_CUTOFF_K} {ndcg_delta_pp:+.2f}pp、MRR {mrr_delta:+.4f}，"
            f"但 Recall@{EVAL_CUTOFF_K} 反而下降 {abs(recall_delta_pp):.2f}pp，且检索耗时 P50 增加 "
            f"{latency_delta:+.2f}ms：字面 bigram 的精确匹配把一部分语义相近但用词不同的片段挤出 top-4，"
            "收益不足以抵消召回损失，最终未采用，线上仍用纯向量检索。"
        )
    else:
        verdict = (
            f"Recall@{EVAL_CUTOFF_K} 仅提升 {recall_delta_pp:+.2f}pp（<1pp 门槛）或延迟明显上升，"
            "收益不足，最终未采用，线上仍用纯向量检索。"
        )
    conclusion = (
        f"字符 bigram BM25 + RRF 混合检索的 Recall@{EVAL_CUTOFF_K} 为 {hybrid_metrics['recall'] * 100:.2f}%"
        f"（纯向量 {vector_metrics['recall'] * 100:.2f}%，{recall_delta_pp:+.2f}pp），"
        f"nDCG@{EVAL_CUTOFF_K} {hybrid_metrics['ndcg'] * 100:.2f}%（{ndcg_delta_pp:+.2f}pp），"
        f"检索耗时 P50 {latency_hybrid:.2f}ms（纯向量 {latency_vector:.2f}ms，{latency_delta:+.2f}ms）。" + verdict
    )
    return {
        "method": "字符 bigram BM25 + 向量 RRF 融合（RRF_K=60）",
        "eval_cutoff_k": EVAL_CUTOFF_K,
        "n_in_queries": in_items,
        "vector_recall_at_4": vector_metrics["recall"],
        "hybrid_recall_at_4": hybrid_metrics["recall"],
        "recall_delta_pp": round(recall_delta_pp, 2),
        "vector_ndcg_at_4": vector_metrics["ndcg"],
        "hybrid_ndcg_at_4": hybrid_metrics["ndcg"],
        "ndcg_delta_pp": round(ndcg_delta_pp, 2),
        "vector_mrr": vector_metrics["mrr"],
        "hybrid_mrr": hybrid_metrics["mrr"],
        "mrr_delta": round(mrr_delta, 6),
        "refusal_accuracy": hybrid_refusal["refusal_accuracy"],
        "false_refusal_rate": hybrid_refusal["false_refusal_rate"],
        "vector_refusal_accuracy": vector_refusal["refusal_accuracy"],
        "latency_p50_ms_vector": round(latency_vector, 3),
        "latency_p50_ms_hybrid": round(latency_hybrid, 3),
        "latency_delta_ms": round(latency_delta, 3),
        "adopted": adopted,
        "conclusion": conclusion,
    }
