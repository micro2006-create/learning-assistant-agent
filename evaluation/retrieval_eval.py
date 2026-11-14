"""检索阶段消融：同一嵌入模型下构建独立内存索引，对 9 组切块/检索参数配置计算指标。

流程（每组配置）：
    data/ 语料 → 按配置切块 → 本地 bge 向量化 → numpy 余弦检索（k + score_threshold）
    → 金标字符区间与 chunk 区间重叠判定相关性 → recall/precision/hit/MRR/nDCG/MAP
    → 库外拒答准确率 / 库内误拒率

同一 chunk_size 的配置共享同一份索引（k 与 threshold 只影响检索期），
因此 9 组配置实际只需构建 3 份索引，全流程可在 3 分钟内跑完。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from evaluation.config import ABLATION_CONFIGS, BASELINE, BEST_CONFIG_WEIGHTS, EVAL_CUTOFF_K
from evaluation.corpus import CorpusFile, build_chunks, corpus_stats
from evaluation.dataset import QueryItem
from evaluation.index import MemoryIndex, embed_queries
from evaluation.metrics import (
    QueryEval,
    aggregate,
    chunk_relevant,
    count_relevant_chunks,
    evaluate_answered,
    refusal_metrics,
    span_overlap,
)
from utils.logger_handler import logger


@dataclass
class ConfigResult:
    """单组配置的评测结果。"""

    label: str
    chunk_size: int
    chunk_overlap: int
    k: int
    threshold: float
    metrics: dict = field(default_factory=dict)
    refusal: dict = field(default_factory=dict)
    n_chunks: int = 0
    duration_s: float = 0.0
    in_evals: list[QueryEval] = field(default_factory=list)

    @property
    def composite_score(self) -> float:
        """最佳配置综合得分：Recall 优先，兼顾排序质量与库外拒答（权重见 config.BEST_CONFIG_WEIGHTS）。"""
        return round(
            BEST_CONFIG_WEIGHTS["recall"] * self.metrics.get("recall", 0.0)
            + BEST_CONFIG_WEIGHTS["ndcg"] * self.metrics.get("ndcg", 0.0)
            + BEST_CONFIG_WEIGHTS["mrr"] * self.metrics.get("mrr", 0.0)
            + BEST_CONFIG_WEIGHTS["refusal"] * self.refusal.get("refusal_accuracy", 0.0),
            6,
        )

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "k": self.k,
            "threshold": self.threshold,
            "n_chunks": self.n_chunks,
            "duration_s": round(self.duration_s, 3),
            "composite_score": self.composite_score,
            "metrics": self.metrics,
            "refusal": self.refusal,
        }


def _evaluate_params(
    chunks,
    index: MemoryIndex,
    queries: list[QueryItem],
    query_vectors,
    k: int,
    threshold: float,
) -> tuple[dict, dict, list[QueryEval]]:
    """用给定 k 与阈值评测一份索引，返回 (检索指标, 拒答指标, 逐条明细)。"""
    in_evals: list[QueryEval] = []
    out_retrieved: list[int] = []
    for position, item in enumerate(queries):
        hits = index.search(query_vectors[position], k=k, threshold=threshold)
        if item.is_refuse:
            out_retrieved.append(len(hits))
            continue
        n_relevant_all = count_relevant_chunks(chunks, item.gold_spans)
        # 统一在 k=EVAL_CUTOFF_K 口径下评估，保证不同检索预算的配置可比较
        in_evals.append(evaluate_answered(item, hits, EVAL_CUTOFF_K, n_relevant_all))
    return aggregate(in_evals), refusal_metrics(in_evals, out_retrieved), in_evals


def _evaluate_config(
    config: dict,
    chunks,
    index: MemoryIndex,
    queries: list[QueryItem],
    query_vectors,
) -> ConfigResult:
    """用一份已构建好的索引评测单组检索参数。"""
    started = time.time()
    k = int(config["k"])
    threshold = float(config["threshold"])
    metrics, refusal, in_evals = _evaluate_params(chunks, index, queries, query_vectors, k, threshold)
    return ConfigResult(
        label=str(config["label"]),
        chunk_size=int(config["chunk_size"]),
        chunk_overlap=int(config["chunk_overlap"]),
        k=k,
        threshold=threshold,
        metrics=metrics,
        refusal=refusal,
        n_chunks=len(chunks),
        duration_s=time.time() - started,
        in_evals=in_evals,
    )


def _calibrate_threshold(
    results: list[ConfigResult],
    chunks,
    index: MemoryIndex,
    queries: list[QueryItem],
    query_vectors,
) -> dict:
    """在最优切块配置上扫描阈值，选出「误拒率 ≤ 5% 前提下库外拒答准确率最高」的阈值。

    返回 {"thresholds": [...], "selected": 0.50, "chunk_size": 300, "chunk_overlap": 56}。
    """
    from evaluation.config import THRESHOLD_MAX_FALSE_REFUSAL, THRESHOLD_SCAN

    if not results:
        return {"thresholds": [], "selected": float(BASELINE["threshold"]), "chunk_size": BASELINE["chunk_size"], "chunk_overlap": BASELINE["chunk_overlap"]}
    # 以「切块维度」比较：取 Recall@k 最高的切块配置作为标定对象
    chunk_result = max(results, key=lambda item: (item.metrics.get("recall", 0.0), -item.chunk_size))
    rows: list[dict] = []
    for threshold in THRESHOLD_SCAN:
        metrics, refusal, _ = _evaluate_params(chunks, index, queries, query_vectors, EVAL_CUTOFF_K, threshold)
        rows.append(
            {
                "threshold": float(threshold),
                "recall": metrics["recall"],
                "precision": metrics["precision"],
                "mrr": metrics["mrr"],
                "ndcg": metrics["ndcg"],
                "refusal_accuracy": refusal["refusal_accuracy"],
                "false_refusal_rate": refusal["false_refusal_rate"],
            }
        )
    feasible = [row for row in rows if row["false_refusal_rate"] <= THRESHOLD_MAX_FALSE_REFUSAL]
    if feasible:
        best_row = max(feasible, key=lambda row: (row["refusal_accuracy"], row["threshold"]))
    else:
        best_row = min(rows, key=lambda row: (row["false_refusal_rate"], -row["refusal_accuracy"]))
    logger.info(
        "[阈值标定]切块 %s/%s 上扫描 %s 个阈值，选定 %.2f（库外拒答 %.4f，库内误拒 %.4f）",
        chunk_result.chunk_size,
        chunk_result.chunk_overlap,
        len(rows),
        best_row["threshold"],
        best_row["refusal_accuracy"],
        best_row["false_refusal_rate"],
    )
    return {
        "thresholds": rows,
        "selected": float(best_row["threshold"]),
        "chunk_size": chunk_result.chunk_size,
        "chunk_overlap": chunk_result.chunk_overlap,
        "constraint": f"库内误拒率 <= {THRESHOLD_MAX_FALSE_REFUSAL:.0%}",
    }



def run_retrieval_stage(
    queries: list[QueryItem],
    corpus: list[CorpusFile],
    configs: list[dict] | None = None,
) -> dict:
    """执行消融实验，返回基线、最优配置、全量结果与 badcase。"""
    from model.factory import embed_model  # 延迟导入，避免仅做静态检查时加载模型

    configs = list(configs or ABLATION_CONFIGS)
    started = time.time()

    logger.info("[检索评测]向量化 %s 条查询", len(queries))
    query_vectors = embed_queries([item.query for item in queries], embed_model)

    # 同一 (chunk_size, overlap) 共享索引
    indexes: dict[tuple[int, int], list] = {}
    index_objects: dict[tuple[int, int], MemoryIndex] = {}
    results: list[ConfigResult] = []
    for config in configs:
        key = (int(config["chunk_size"]), int(config["chunk_overlap"]))
        if key not in indexes:
            logger.info("[检索评测]构建索引 chunk_size=%s overlap=%s", key[0], key[1])
            chunks = build_chunks(corpus, key[0], key[1])
            indexes[key] = chunks
            index_objects[key] = MemoryIndex.build(chunks, embed_model)
        result = _evaluate_config(config, indexes[key], index_objects[key], queries, query_vectors)
        logger.info(
            "[检索评测]%s recall=%.4f ndcg=%.4f mrr=%.4f，耗时 %.1fs",
            result.label,
            result.metrics.get("recall", 0.0),
            result.metrics.get("ndcg", 0.0),
            result.metrics.get("mrr", 0.0),
            result.duration_s,
        )
        results.append(result)

    baseline = next((item for item in results if item.label == BASELINE["label"]), results[0])

    # 阈值专项标定：在最优切块配置上扫阈值（库外拒答 vs 库内误拒），选出可上线阈值
    best_chunk_result = max(results, key=lambda item: (item.metrics.get("recall", 0.0), -item.chunk_size))
    calibration = _calibrate_threshold(
        results,
        indexes[(best_chunk_result.chunk_size, best_chunk_result.chunk_overlap)],
        index_objects[(best_chunk_result.chunk_size, best_chunk_result.chunk_overlap)],
        queries,
        query_vectors,
    )
    # 若矩阵里没有「最优切块 + 标定阈值 + k=4」这一组，则动态补一组，保证 best_config 可直接落地
    target_key = (
        calibration["chunk_size"],
        calibration["chunk_overlap"],
        EVAL_CUTOFF_K,
        round(calibration["selected"], 2),
    )
    exists = any(
        (item.chunk_size, item.chunk_overlap, item.k, round(item.threshold, 2)) == target_key for item in results
    )
    if not exists:
        calibrated_config = {
            "label": (
                f"calibrated({calibration['chunk_size']}/{calibration['chunk_overlap']},"
                f"k={EVAL_CUTOFF_K},th={calibration['selected']:.2f})"
            ),
            "chunk_size": calibration["chunk_size"],
            "chunk_overlap": calibration["chunk_overlap"],
            "k": EVAL_CUTOFF_K,
            "threshold": calibration["selected"],
        }
        results.append(
            _evaluate_config(
                calibrated_config,
                indexes[(calibration["chunk_size"], calibration["chunk_overlap"])],
                index_objects[(calibration["chunk_size"], calibration["chunk_overlap"])],
                queries,
                query_vectors,
            )
        )

    best = max(results, key=lambda item: (item.composite_score, item.metrics.get("recall", 0.0)))
    # 与生产同一切块口径（无需重建索引）的最优配置：其参数差异仅涉及检索期参数，
    # 可直接回写线上；用于在「离线最优需重建索引」时给出立即可上线的调参建议。
    production_compatible = max(
        (
            item
            for item in results
            if item.chunk_size == int(BASELINE["chunk_size"]) and item.chunk_overlap == int(BASELINE["chunk_overlap"])
        ),
        key=lambda item: (item.composite_score, item.metrics.get("recall", 0.0)),
    )

    baseline_chunks = indexes[(int(BASELINE["chunk_size"]), int(BASELINE["chunk_overlap"]))]
    best_chunks = indexes[(best.chunk_size, best.chunk_overlap)]
    stats = corpus_stats(corpus, best_chunks)
    stats["corpus_chunks_baseline_800"] = len(baseline_chunks)
    stats["corpus_chunks_note"] = "corpus_chunks 为最优（最终生产）切块口径；corpus_chunks_baseline_800 为旧线上 800/150 口径"
    badcases = _build_badcases(best, queries, best_chunks, query_vectors, index_objects)

    # 可选对照实验：字面 bigram BM25 + 向量 RRF 混合检索（只做离线段评估，不改变生产链路）
    from evaluation.hybrid import run_hybrid_trial

    hybrid_trial = run_hybrid_trial(
        best_chunks,
        index_objects[(best.chunk_size, best.chunk_overlap)],
        queries,
        query_vectors,
        best.k,
        best.threshold,
    )
    elapsed = time.time() - started

    return {
        "results": results,
        "baseline": baseline,
        "best": best,
        "production_compatible": production_compatible,
        "threshold_calibration": calibration,
        "corpus": stats,
        "badcases": badcases,
        "hybrid_trial": hybrid_trial,
        "duration_s": elapsed,
        "n_configs": len(results),
    }


def _retrieved_preview(
    item: QueryItem,
    hits: list[tuple],
    top_n: int = 5,
) -> list[dict]:
    """把检索结果整理成报告用的紧凑结构（badcase 展示）。"""
    preview: list[dict] = []
    for chunk, score in hits[:top_n]:
        overlap = max((span_overlap(chunk, span) for span in item.gold_spans), default=0)
        preview.append(
            {
                "doc": chunk.doc,
                "page": chunk.page,
                "start": chunk.start,
                "end": chunk.end,
                "score": round(float(score), 4),
                "gold_overlap": overlap,
                "snippet": chunk.text[:110].replace("\n", " "),
            }
        )
    return preview


def _build_badcases(
    best: ConfigResult,
    queries: list[QueryItem],
    chunks,
    query_vectors,
    index_objects: dict[tuple[int, int], MemoryIndex],
    limit: int = 10,
) -> list[dict]:
    """挑选最有分析价值的 badcase：先按 recall 低、再按 MRR 低排序。"""
    index = index_objects[(best.chunk_size, best.chunk_overlap)]
    evals_by_id = {item.query_id: item for item in best.in_evals}
    rows: list[dict] = []
    for position, item in enumerate(queries):
        if item.is_refuse:
            continue
        hits = index.search(query_vectors[position], k=best.k, threshold=best.threshold)
        evaluation = evals_by_id[item.id]
        if evaluation.recall >= 1.0 and evaluation.mrr > 0.5:
            continue
        rows.append(
            {
                "id": item.id,
                "query": item.query,
                "type": item.type,
                "recall": round(evaluation.recall, 3),
                "mrr": round(evaluation.mrr, 3),
                "precision": round(evaluation.precision, 3),
                "n_retrieved": evaluation.n_retrieved,
                "n_spans": evaluation.n_spans,
                "n_covered_spans": evaluation.n_covered_spans,
                "gold_spans": [
                    {
                        "doc": span.doc,
                        "start": span.start,
                        "end": span.end,
                        "note": span.note,
                    }
                    for span in item.gold_spans
                ],
                "retrieved": _retrieved_preview(item, hits),
            }
        )
    rows.sort(key=lambda row: (row["recall"], -row["n_spans"], row["mrr"], row["precision"]))
    return rows[:limit]
