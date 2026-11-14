"""检索指标与拒答指标。

指标口径（务必与 dataset/README.md 保持一致）：
- 相关性由「金标字符区间」与「chunk 字符区间」的重叠判定，与切块粒度解耦：
  一个 chunk 支撑某个 gold span 当且仅当
      overlap >= max(40, min(0.5*span_len, 0.5*chunk_len, 300))
  其中 span_len 为金标区间字符数，chunk_len 为片段字符数；
- recall@k：被 top-k 中至少一个 chunk 支撑的 gold span 占比（多跳问题按 span 平均，
  因此跨文档两条都命中才算 1.0）；
- hit@k：top-k 中是否至少支撑一个 gold span（1/0）；
- precision@k：top-k 中与任一 gold span 相关性成立的 chunk 占比（分母固定为 k，符合 IR 惯例，
  阈值过滤导致返回数不足 k 时同样计 0 分，如实反映「返回不足」的代价）；
- MRR：第一个相关 chunk 的排名倒数；
- nDCG@k：二值收益，IDCG 按该配置下「全库相关 chunk 数」构造理想排序；
- MAP@k：以全库相关 chunk 数为分母的平均精度；
- 库外拒答准确率：expect=refuse 的问题检索结果为空（阈值过滤后）的比例；
- 库内误拒率：expect=answer 的问题检索结果为空的比例。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from evaluation.config import MAX_REQUIRED_OVERLAP, MIN_OVERLAP_CHARS
from evaluation.corpus import Chunk
from evaluation.dataset import GoldSpan, QueryItem


def required_overlap(span_len: int, chunk_len: int) -> float:
    """判定「chunk 支撑 gold span」所需的最小重叠字符数。"""
    return max(
        MIN_OVERLAP_CHARS,
        min(0.5 * span_len, 0.5 * chunk_len, MAX_REQUIRED_OVERLAP),
    )


def span_overlap(chunk: Chunk, span: GoldSpan) -> int:
    """chunk 与 gold span 的重叠字符数；不同文档/页返回 0。"""
    if chunk.doc != span.doc:
        return 0
    if span.is_page_span:
        return chunk.length if chunk.page == span.page else 0
    if chunk.page != span.page:
        return 0
    return max(0, min(chunk.end, span.end) - max(chunk.start, span.start))


def chunk_supports(chunk: Chunk, span: GoldSpan) -> bool:
    """chunk 是否足以支撑该金标区间（用于统计覆盖与引用支撑）。"""
    if chunk.doc != span.doc:
        return False
    if span.is_page_span:
        return chunk.page == span.page
    overlap = span_overlap(chunk, span)
    return overlap >= required_overlap(span.length, chunk.length)


def span_covered(span: GoldSpan, chunks: list[Chunk]) -> bool:
    """该 gold span 是否被给定 chunk 列表中的任意一个支撑。"""
    return any(chunk_supports(chunk, span) for chunk in chunks)


def chunk_relevant(chunk: Chunk, spans: tuple[GoldSpan, ...]) -> bool:
    """chunk 是否与任一 gold span 相关（用于 precision / MRR / nDCG / MAP）。"""
    return any(chunk_supports(chunk, span) for span in spans)


def count_relevant_chunks(chunks: list[Chunk], spans: tuple[GoldSpan, ...]) -> int:
    """当前切块口径下、与任一 gold span 相关的 chunk 总数（nDCG 的 IDCG 与 MAP 分母）。"""
    return sum(1 for chunk in chunks if chunk_relevant(chunk, spans))


@dataclass
class QueryEval:
    """单条库内问题的检索评测结果。"""

    query_id: str
    query_type: str
    k: int
    n_spans: int
    n_covered_spans: int
    n_retrieved: int
    n_relevant_all: int
    relevant_flags: list[int] = field(default_factory=list)
    recall: float = 0.0
    precision: float = 0.0
    hit: float = 0.0
    mrr: float = 0.0
    ndcg: float = 0.0
    ap: float = 0.0

    def as_dict(self) -> dict:
        return {
            "id": self.query_id,
            "type": self.query_type,
            "k": self.k,
            "n_spans": self.n_spans,
            "n_covered_spans": self.n_covered_spans,
            "n_retrieved": self.n_retrieved,
            "n_relevant_all": self.n_relevant_all,
            "recall": round(self.recall, 6),
            "precision": round(self.precision, 6),
            "hit": self.hit,
            "mrr": round(self.mrr, 6),
            "ndcg": round(self.ndcg, 6),
            "ap": round(self.ap, 6),
        }


def evaluate_answered(item: QueryItem, hits: list[tuple[Chunk, float]], k: int, n_relevant_all: int) -> QueryEval:
    """计算一条库内问题的全部检索指标。"""
    top = [chunk for chunk, _score in hits[:k]]
    spans = item.gold_spans
    covered = [span_covered(span, top) for span in spans]
    n_covered = sum(1 for flag in covered if flag)
    relevant_flags = [1 if chunk_relevant(chunk, spans) else 0 for chunk in top]

    recall = n_covered / len(spans) if spans else 0.0
    hit = 1.0 if n_covered > 0 else 0.0
    precision = sum(relevant_flags) / k if k > 0 else 0.0

    mrr = 0.0
    for rank, flag in enumerate(relevant_flags, start=1):
        if flag:
            mrr = 1.0 / rank
            break

    dcg = sum(flag / np.log2(rank + 1) for rank, flag in enumerate(relevant_flags, start=1))
    ideal_hits = min(k, n_relevant_all)
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = float(dcg / idcg) if idcg > 0 else 0.0

    ap = 0.0
    if n_relevant_all > 0:
        cumulative = 0
        for rank, flag in enumerate(relevant_flags, start=1):
            if flag:
                cumulative += 1
                ap += (cumulative / rank) * flag
        ap = ap / n_relevant_all

    return QueryEval(
        query_id=item.id,
        query_type=item.type,
        k=k,
        n_spans=len(spans),
        n_covered_spans=n_covered,
        n_retrieved=len(hits),
        n_relevant_all=n_relevant_all,
        relevant_flags=relevant_flags,
        recall=recall,
        precision=precision,
        hit=hit,
        mrr=mrr,
        ndcg=float(ndcg),
        ap=float(ap),
    )


def aggregate(evals: list[QueryEval]) -> dict:
    """对一组库内问题的指标求平均。"""
    if not evals:
        return {"n_evaluated": 0, "recall": 0.0, "precision": 0.0, "hit": 0.0, "mrr": 0.0, "ndcg": 0.0, "map": 0.0}
    keys = ("recall", "precision", "hit", "mrr", "ndcg", "ap")
    result = {key: round(float(np.mean([getattr(item, key) for item in evals])), 6) for key in keys}
    result["map"] = result.pop("ap")
    result["n_evaluated"] = len(evals)
    return result


def refusal_metrics(in_evals: list[QueryEval], out_retrieved_counts: list[int]) -> dict:
    """拒答指标：库外拒答准确率 + 库内误拒率。"""
    out_total = len(out_retrieved_counts)
    out_refused = sum(1 for count in out_retrieved_counts if count == 0)
    in_total = len(in_evals)
    in_refused = sum(1 for item in in_evals if item.n_retrieved == 0)
    return {
        "refusal_accuracy": round(out_refused / out_total, 6) if out_total else 0.0,
        "false_refusal_rate": round(in_refused / in_total, 6) if in_total else 0.0,
        "n_out_evaluated": out_total,
        "n_out_refused": out_refused,
        "n_in_false_refused": in_refused,
    }


def percentile(values: list[float], p: float) -> float:
    """最近秩法分位数（p 取 0~100），空列表返回 0。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(np.ceil(p / 100.0 * len(ordered))) - 1
    return float(ordered[min(max(index, 0), len(ordered) - 1)])
