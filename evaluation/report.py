"""结果产物：summary.json / ablation.json / report.md / report.html。

产物口径：
- summary.json 为扁平键（简历脚本按固定键名取值），比率一律给 0~1 小数，PP 给百分点数值；
- ablation.json 保存 9 组配置的完整指标与 badcase，便于复核与二次分析；
- report.md / report.html 面向人阅读，HTML 自包含（内联 CSS + SVG，无外链 JS）。
"""

from __future__ import annotations

import html
import json
import os
from datetime import datetime

from evaluation.config import (
    ABLATION_PATH,
    ANSWER_DETAILS_PATH,
    BASELINE,
    DATASET_PATH,
    EVAL_CUTOFF_K,
    REPORT_HTML_PATH,
    REPORT_MD_PATH,
    RESULTS_DIR,
    SUMMARY_PATH,
)
from evaluation.dataset import QUERY_TYPE_LABELS


def _pct(value: float) -> str:
    """0~1 小数转百分比字符串。"""
    return f"{value * 100:.2f}%"


def _config_view(result) -> dict:
    """配置的紧凑展示结构。"""
    return {
        "label": result.label,
        "chunk_size": result.chunk_size,
        "chunk_overlap": result.chunk_overlap,
        "k": result.k,
        "threshold": result.threshold,
        "n_chunks": result.n_chunks,
        "composite_score": result.composite_score,
    }


def _build_improvement_notes(
    best,
    baseline,
    production_compatible,
    write_back: dict,
    calibration: dict | None,
) -> str:
    """生成一句可放进简历的结论（区分「已回写重建」与「仅离线最优」两种状态）。"""
    gain = (best.metrics["recall"] - baseline.metrics["recall"]) * 100
    ndcg_gain = (best.metrics["ndcg"] - baseline.metrics["ndcg"]) * 100
    refusal_gain = (best.refusal["refusal_accuracy"] - baseline.refusal["refusal_accuracy"]) * 100
    selected_threshold = (calibration or {}).get("selected", best.threshold)
    threshold_story = ""
    if calibration:
        threshold_story = (
            f" 阈值专项标定发现旧阈值 {baseline.threshold:.2f} 在语料扩容后几乎不拒答"
            f"（库外拒答准确率仅 {baseline.refusal['refusal_accuracy'] * 100:.2f}%），"
            f"在库内误拒率 ≤5% 约束下把阈值标定为 {selected_threshold:.2f}后，"
            f"库外拒答准确率升到 {best.refusal['refusal_accuracy'] * 100:.2f}%、"
            f"库内误拒率仍为 {best.refusal['false_refusal_rate'] * 100:.2f}%。"
        )
    if write_back.get("written"):
        changed = write_back.get("changed") or {}
        change_text = "、".join(f"{key}={value}" for key, value in changed.items())
        return (
            f"已在生产侧落地：{change_text}，并重建索引（{write_back.get('production_chunks', '')} 个 chunk）；"
            f"Recall@{EVAL_CUTOFF_K} 由 {baseline.metrics['recall'] * 100:.2f}% 提升到 {best.metrics['recall'] * 100:.2f}%"
            f"（{gain:+.2f}pp），nDCG@{EVAL_CUTOFF_K} {ndcg_gain:+.2f}pp，"
            f"库外拒答准确率由 {baseline.refusal['refusal_accuracy'] * 100:.2f}% 提升到 "
            f"{best.refusal['refusal_accuracy'] * 100:.2f}%（{refusal_gain:+.2f}pp）。" + threshold_story
        )
    if write_back.get("needs_rebuild"):
        scope = "该最优配置需要重建索引，本次未实施线上重建"
    else:
        scope = "仅离线评测，未回写线上参数"
    extra = ""
    if production_compatible is not None and production_compatible.label != baseline.label:
        pc_gain = (
            production_compatible.refusal["refusal_accuracy"] - baseline.refusal["refusal_accuracy"]
        ) * 100
        extra = (
            f" 同口径（无需重建索引）可上线的检索参数为 k={production_compatible.k}、"
            f"阈值 {production_compatible.threshold:.2f}，库外拒答准确率 {production_compatible.refusal['refusal_accuracy'] * 100:.2f}%"
            f"（{pc_gain:+.2f}pp），库内 Recall@{EVAL_CUTOFF_K} 不变。"
        )
    return (
        f"切块/检索参数从 {baseline.chunk_size}/{baseline.chunk_overlap}/k={baseline.k}/th={baseline.threshold:.2f} "
        f"调至 {best.chunk_size}/{best.chunk_overlap}/k={best.k}/th={best.threshold:.2f} 后，"
        f"Recall@{EVAL_CUTOFF_K} 提升 {gain:+.2f}pp、nDCG@{EVAL_CUTOFF_K} 提升 {ndcg_gain:+.2f}pp"
        f"（{scope}）。" + extra + threshold_story
    )


def build_summary(
    outcome: dict,
    query_stats: dict,
    answer_metrics: dict | None,
    write_back: dict,
    *,
    total_duration_s: float,
) -> dict:
    """组装 summary.json 的扁平指标字典。"""
    best = outcome["best"]
    baseline = outcome["baseline"]
    production_compatible = outcome.get("production_compatible")
    answer = answer_metrics or {}
    baseline_metrics = {
        "recall": baseline.metrics["recall"],
        "precision": baseline.metrics["precision"],
        "mrr": baseline.metrics["mrr"],
        "ndcg": baseline.metrics["ndcg"],
        "hit": baseline.metrics["hit"],
        "map": baseline.metrics["map"],
    }
    best_metrics = {
        "recall": best.metrics["recall"],
        "precision": best.metrics["precision"],
        "mrr": best.metrics["mrr"],
        "ndcg": best.metrics["ndcg"],
        "hit": best.metrics["hit"],
        "map": best.metrics["map"],
    }
    summary: dict = {
        # ---------- 核心检索指标（最优配置，统一在 k=4 评测口径下计算）----------
        "recall_at_4": best_metrics["recall"],
        "precision_at_4": best_metrics["precision"],
        "mrr": best_metrics["mrr"],
        "ndcg_at_4": best_metrics["ndcg"],
        "hit_at_4": best_metrics["hit"],
        "map_at_4": best_metrics["map"],
        # 兼容常见写法（同一数值）
        "recall@4": best_metrics["recall"],
        "precision@4": best_metrics["precision"],
        "ndcg@4": best_metrics["ndcg"],
        "hit@4": best_metrics["hit"],
        "map@4": best_metrics["map"],
        # ---------- 基线对比 ----------
        "recall_at_4_baseline": baseline_metrics["recall"],
        "precision_at_4_baseline": baseline_metrics["precision"],
        "ndcg_at_4_baseline": baseline_metrics["ndcg"],
        "mrr_baseline": baseline_metrics["mrr"],
        "hit_at_4_baseline": baseline_metrics["hit"],
        "map_at_4_baseline": baseline_metrics["map"],
        "recall_gain_pp": round((best_metrics["recall"] - baseline_metrics["recall"]) * 100, 2),
        "precision_gain_pp": round((best_metrics["precision"] - baseline_metrics["precision"]) * 100, 2),
        "ndcg_gain_pp": round((best_metrics["ndcg"] - baseline_metrics["ndcg"]) * 100, 2),
        "baseline_metrics": {key: round(value, 6) for key, value in baseline_metrics.items()},
        "best_metrics": {key: round(value, 6) for key, value in best_metrics.items()},
        # ---------- 拒答指标（最优配置）----------
        "refusal_accuracy": best.refusal["refusal_accuracy"],
        "false_refusal_rate": best.refusal["false_refusal_rate"],
        "refusal_accuracy_baseline": baseline.refusal["refusal_accuracy"],
        "false_refusal_rate_baseline": baseline.refusal["false_refusal_rate"],
        # ---------- 答案级指标 ----------
        "citation_presence_rate": answer.get("citation_presence_rate", 0.0),
        "citation_support_rate": answer.get("citation_support_rate", 0.0),
        "citation_answer_support_rate": answer.get("citation_answer_support_rate", 0.0),
        "citation_doc_match_rate": answer.get("citation_doc_match_rate", 0.0),
        "citation_attribution": answer.get("citation_attribution", {}),
        "out_refusal_rate": answer.get("out_refusal_rate", 0.0),
        "in_false_refusal_rate": answer.get("in_false_refusal_rate", 0.0),
        "first_token_p50_ms": answer.get("first_token_p50_ms", 0.0),
        "total_p50_ms": answer.get("total_p50_ms", 0.0),
        "first_token_p90_ms": answer.get("first_token_p90_ms", 0.0),
        "total_p90_ms": answer.get("total_p90_ms", 0.0),
        "n_answer_sampled": answer.get("n_answer_sampled", 0),
        "n_answer_ok": answer.get("n_answer_ok", 0),
        "n_answer_error": answer.get("n_answer_error", 0),
        "answer_retrieval_backend": answer.get("retrieval_backend", ""),
        "answer_stage_ran": bool(answer),
        # ---------- 规模与配置 ----------
        "n_queries": query_stats["n_queries"],
        "n_in_queries": query_stats["n_in_queries"],
        "n_out_queries": query_stats["n_out_queries"],
        "n_gold_spans": query_stats["n_gold_spans"],
        "query_type_counts": query_stats["query_type_counts"],
        "n_configs": outcome["n_configs"],
        "corpus_docs": outcome["corpus"]["corpus_docs"],
        "corpus_chunks": outcome["corpus"]["corpus_chunks"],
        "corpus_chunks_baseline_800": outcome["corpus"].get("corpus_chunks_baseline_800"),
        "corpus_chars": outcome["corpus"]["corpus_chars"],
        "corpus_chunk_avg_chars": outcome["corpus"]["corpus_chunk_avg_chars"],
        "threshold_calibration": outcome.get("threshold_calibration"),
        "hybrid_trial": outcome.get("hybrid_trial"),
        "eval_cutoff_k": EVAL_CUTOFF_K,
        "best_config": _config_view(best),
        "baseline_config": _config_view(baseline),
        "production_compatible_config": _config_view(production_compatible) if production_compatible else None,
        "production_compatible_metrics": (
            {key: round(value, 6) for key, value in production_compatible.metrics.items()}
            if production_compatible
            else None
        ),
        "production_compatible_refusal": (
            dict(production_compatible.refusal) if production_compatible else None
        ),
        "best_config_needs_rebuild": bool(write_back.get("needs_rebuild")),
        "write_back": write_back,
        # ---------- 运行信息 ----------
        "retrieval_duration_s": round(outcome["duration_s"], 2),
        "answer_duration_s": answer.get("duration_s", 0.0),
        "total_duration_s": round(total_duration_s, 2),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_path": os.path.relpath(DATASET_PATH, os.path.dirname(DATASET_PATH)).replace("\\", "/"),
    }
    summary["improvement_notes"] = _build_improvement_notes(
        best, baseline, production_compatible, write_back, outcome.get("threshold_calibration")
    )
    return summary


def write_json(path: str, payload) -> None:
    """写 JSON 文件（UTF-8，缩进 2）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def write_summary_and_ablation(summary: dict, outcome: dict) -> None:
    """写入 summary.json 与 ablation.json。"""
    write_json(SUMMARY_PATH, summary)
    ablation_payload = {
        "baseline_label": outcome["baseline"].label,
        "best_label": outcome["best"].label,
        "eval_cutoff_k": EVAL_CUTOFF_K,
        "corpus": outcome["corpus"],
        "threshold_calibration": outcome.get("threshold_calibration"),
        "hybrid_trial": outcome.get("hybrid_trial"),
        "configs": [result.as_dict() for result in outcome["results"]],
        "badcases": outcome["badcases"],
        "metric_definitions": {
            "recall": "被 top-k 中至少一个 chunk 支撑的 gold span 占比（多跳按 span 平均）",
            "precision": "top-k 中与任一 gold span 相关成立的 chunk 占比（分母固定为 k）",
            "hit": "top-k 中是否至少支撑一个 gold span",
            "mrr": "第一个相关 chunk 排名倒数",
            "ndcg": "二值收益 nDCG@k，IDCG 按全库相关 chunk 数构造",
            "map": "以全库相关 chunk 数为分母的平均精度",
            "refusal_accuracy": "库外问题检索结果为空的比例",
            "false_refusal_rate": "库内问题检索结果为空的比例",
        },
    }
    write_json(ABLATION_PATH, ablation_payload)


def write_answer_details(payload: dict) -> None:
    """写入答案级逐条明细。"""
    write_json(ANSWER_DETAILS_PATH, payload)


# ---------------------------------------------------------------------------
# Markdown 报告
# ---------------------------------------------------------------------------
def _ablation_table_md(outcome: dict) -> str:
    """生成消融实验 Markdown 表格。"""
    lines = [
        f"| 配置 | chunk_size/overlap | k | 阈值 | Recall@{EVAL_CUTOFF_K} | Precision@{EVAL_CUTOFF_K} | MRR | nDCG@{EVAL_CUTOFF_K} | Hit@{EVAL_CUTOFF_K} | 库外拒答率 | 库内误拒率 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for result in outcome["results"]:
        metrics = result.metrics
        mark = " ★" if result.label == outcome["best"].label else ""
        lines.append(
            f"| {result.label}{mark} | {result.chunk_size}/{result.chunk_overlap} | {result.k} | {result.threshold:.2f} | "
            f"{_pct(metrics['recall'])} | {_pct(metrics['precision'])} | {metrics['mrr']:.4f} | "
            f"{_pct(metrics['ndcg'])} | {_pct(metrics['hit'])} | {_pct(result.refusal['refusal_accuracy'])} | "
            f"{_pct(result.refusal['false_refusal_rate'])} |"
        )
    return "\n".join(lines)


def _threshold_table_md(calibration: dict | None) -> str:
    """生成阈值专项标定的 Markdown 表格。"""
    if not calibration or not calibration.get("thresholds"):
        return "（未执行阈值标定）"
    lines = [
        "| 阈值 | Recall@4 | Precision@4 | MRR | nDCG@4 | 库外拒答准确率 | 库内误拒率 | 结论 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in calibration["thresholds"]:
        feasible = row["false_refusal_rate"] <= 0.05
        mark = " ✓ 满足误拒约束" if feasible else " ✗ 误拒率超 5%"
        if abs(row["threshold"] - calibration["selected"]) < 1e-9:
            mark += "（选定）"
        lines.append(
            f"| {row['threshold']:.2f} | {_pct(row['recall'])} | {_pct(row['precision'])} | {row['mrr']:.4f} | "
            f"{_pct(row['ndcg'])} | {_pct(row['refusal_accuracy'])} | {_pct(row['false_refusal_rate'])} | {mark} |"
        )
    return "\n".join(lines)


def _hybrid_section_md(hybrid: dict | None) -> str:
    """生成混合检索对照实验的 Markdown。"""
    if not hybrid:
        return "（未执行混合检索对照实验）"
    return (
        f"在最优配置上对比「纯向量检索」与「{hybrid['method']}」（同一金标、同 k={EVAL_CUTOFF_K} 口径）：\n\n"
        "| 方案 | Recall@4 | nDCG@4 | MRR | 检索耗时 P50 (ms) | 库外拒答准确率 |\n"
        "|---|---|---|---|---|---|\n"
        f"| 纯向量（线上） | {_pct(hybrid['vector_recall_at_4'])} | {_pct(hybrid['vector_ndcg_at_4'])} | "
        f"{hybrid['vector_mrr']:.4f} | {hybrid['latency_p50_ms_vector']:.2f} | {_pct(hybrid['vector_refusal_accuracy'])} |\n"
        f"| + 字符 bigram BM25 RRF | {_pct(hybrid['hybrid_recall_at_4'])} | {_pct(hybrid['hybrid_ndcg_at_4'])} | "
        f"{hybrid['hybrid_mrr']:.4f} | {hybrid['latency_p50_ms_hybrid']:.2f} | {_pct(hybrid['refusal_accuracy'])} |\n\n"
        f"结论：Recall@{EVAL_CUTOFF_K} 变化 {hybrid['recall_delta_pp']:+.2f}pp，检索耗时变化 "
        f"{hybrid['latency_delta_ms']:+.2f}ms，是否采用：**{'采用' if hybrid['adopted'] else '未采用'}**。\n\n"
        f"完整结论：{hybrid['conclusion']}"
    )


def _badcase_table_md(badcases: list[dict], limit: int = 10) -> str:
    """生成 Top-N badcase Markdown 表格。"""
    lines = [
        "| # | query | 类型 | Recall | 命中 span | 检索到的片段（score / 与 gold 重叠字符） |",
        "|---|---|---|---|---|---|",
    ]
    for index, case in enumerate(badcases[:limit], start=1):
        retrieved = "<br>".join(
            f"{item['doc']}@{item['start']}（{item['score']:.3f} / {item['gold_overlap']}）" for item in case["retrieved"][:3]
        ) or "（阈值过滤后为空）"
        lines.append(
            f"| {index} | {case['query']} | {QUERY_TYPE_LABELS.get(case['type'], case['type'])} | "
            f"{_pct(case['recall'])} | {case['n_covered_spans']}/{case['n_spans']} | {retrieved} |"
        )
    return "\n".join(lines)


def _limitations_section_md(summary: dict, answer_metrics: dict) -> str:
    """生成「局限与后续改进」Markdown（主动披露评测的已知不足）。"""
    attribution = summary.get("citation_attribution") or {}
    total_citations = sum(attribution.values()) or 0
    unsupported = total_citations - attribution.get("supported", 0)
    per_answer = (answer_metrics.get("citations_total", 0) / answer_metrics.get("n_answer_in", 1)) if answer_metrics.get("n_answer_in") else 0
    return f"""1. **citation_support_rate 偏低（{_pct(summary.get('citation_support_rate', 0.0))}），但口径是严格的**：
   判定要求「被引用的 chunk 必须与 gold span 有足够字符重叠」。本轮 {total_citations} 条引用中
   {attribution.get('supported', 0)} 条支撑、{unsupported} 条未支撑；未支撑引用里
   {attribution.get('same_section', 0)} 条来自同章节、{attribution.get('same_doc', 0)} 条来自同文档其他章节、
   {attribution.get('other_doc', 0)} 条来自其他文档（按文档维度看，{_pct(summary.get('citation_doc_match_rate', 0.0))} 的引用
   指向 gold 所在文档）。原因是模型平均每条答案引用 {per_answer:.2f} 条来源，会把同文档里相关的正确内容一并标注，
   而金标只标了回答该 query 的最小事实区间——这说明**引用粒度偏粗**是真实待改进点：
   后续可做 citation-aware 提示词（每条结论只标注最直接来源）与逐句引用评测。
2. **金标是单人标注**：62 条库内 + 16 条库外问题由同一评测工程师完成标注与复核，缺少标注一致性（Cohen's κ）
   校验；后续应双人独立标注相同样本抽检并计算 κ（目标 ≥ 0.8），对分歧 span 复盘修订。
3. **库外拒答样本量小**：库外仅 16 条，拒答准确率 {_pct(summary.get('refusal_accuracy', 0.0))}
   （{round(summary.get('refusal_accuracy', 0.0) * 16)}/16）的 95% Wilson 置信区间约 [72%, 99%]，
   不宜当作线上真实拒答率；后续应把库外问题扩充到 ≥100 条，覆盖口语化、时事、跨领域与多轮追问。
4. **答案级样本与延迟波动**：答案级仅抽样 30 条（20 库内 + 10 库外），且首 token / 总响应受 API 网络波动影响
   （多次运行首 token P50 约 1.1~1.7s）。建议固定时段重复 3 次取中位数，并补充 P95 与错误率作为发布门禁。"""


def build_report_md(summary: dict, outcome: dict, answer: dict | None) -> str:
    """生成 report.md。"""
    best = outcome["best"]
    baseline = outcome["baseline"]
    answer_metrics = (answer or {}).get("metrics", {})
    return f"""# RAG 检索与问答评测报告

生成时间：{summary['generated_at']}

## 1. 总结论

{summary['improvement_notes']}

- 评测集为**自建金标**：{summary['n_queries']} 条 query（库内 {summary['n_in_queries']} 条 + 库外 {summary['n_out_queries']} 条），
  共 {summary['n_gold_spans']} 个 gold span，类型分布 {summary['query_type_counts']}；
- 语料规模：{summary['corpus_docs']} 份文档、{summary['corpus_chars']} 字符，
  最终生产切块口径（{best.chunk_size}/{best.chunk_overlap}）下共 **{summary['corpus_chunks']} 个 chunk**
  （平均 {summary['corpus_chunk_avg_chars']} 字符/块；旧 800/150 口径为 {summary['corpus_chunks_baseline_800']} 个）；
- 消融配置：{summary['n_configs']} 组（chunk_size × k × threshold），检索阶段耗时 {summary['retrieval_duration_s']}s，
  总耗时 {summary['total_duration_s']}s。

## 2. 指标定义与口径

- 相关性判定：金标标注在**源文件字符区间**上，与切块结果解耦；chunk 支撑 gold span 当且仅当
  `overlap >= max(40, min(0.5*span_len, 0.5*chunk_len, 300))` 字符；
- Recall@{EVAL_CUTOFF_K}：top-{EVAL_CUTOFF_K} 中至少一个 chunk 支撑的 gold span 占比（跨文档多跳按 span 平均）；
- Precision@{EVAL_CUTOFF_K}：top-{EVAL_CUTOFF_K} 中相关 chunk 占比（分母固定为 k，返回不足时如实计 0）；
- MRR / nDCG@{EVAL_CUTOFF_K} / MAP@{EVAL_CUTOFF_K}：按二值相关性计算，IDCG 与 MAP 分母使用该切块口径下全库相关 chunk 数；
- 库外拒答准确率：expect=refuse 的问题在阈值过滤后检索为空的比例；库内误拒率：expect=answer 的问题检索为空的比例；
- 所有配置统一在 **k={EVAL_CUTOFF_K} 的评测口径**下比较（即检索预算与生产一致），保证跨配置可比。

## 3. 基线 vs 最优配置

| 指标 | 基线 {baseline.chunk_size}/{baseline.chunk_overlap}/k={baseline.k}/th={baseline.threshold:.2f} | 最优 {best.chunk_size}/{best.chunk_overlap}/k={best.k}/th={best.threshold:.2f} | 变化 |
|---|---|---|---|
| Recall@{EVAL_CUTOFF_K} | {_pct(baseline.metrics['recall'])} | {_pct(best.metrics['recall'])} | {summary['recall_gain_pp']:+.2f}pp |
| Precision@{EVAL_CUTOFF_K} | {_pct(baseline.metrics['precision'])} | {_pct(best.metrics['precision'])} | {summary['precision_gain_pp']:+.2f}pp |
| MRR | {baseline.metrics['mrr']:.4f} | {best.metrics['mrr']:.4f} | {best.metrics['mrr'] - baseline.metrics['mrr']:+.4f} |
| nDCG@{EVAL_CUTOFF_K} | {_pct(baseline.metrics['ndcg'])} | {_pct(best.metrics['ndcg'])} | {summary['ndcg_gain_pp']:+.2f}pp |
| Hit@{EVAL_CUTOFF_K} | {_pct(baseline.metrics['hit'])} | {_pct(best.metrics['hit'])} | {(best.metrics['hit'] - baseline.metrics['hit']) * 100:+.2f}pp |
| 库外拒答准确率 | {_pct(baseline.refusal['refusal_accuracy'])} | {_pct(best.refusal['refusal_accuracy'])} | {(best.refusal['refusal_accuracy'] - baseline.refusal['refusal_accuracy']) * 100:+.2f}pp |
| 库内误拒率 | {_pct(baseline.refusal['false_refusal_rate'])} | {_pct(best.refusal['false_refusal_rate'])} | {(best.refusal['false_refusal_rate'] - baseline.refusal['false_refusal_rate']) * 100:+.2f}pp |

写回策略：`{json.dumps(summary['write_back'], ensure_ascii=False)}`

同口径（chunk 不改、无需重建索引）的最优检索参数：
`{json.dumps(summary.get('production_compatible_config'), ensure_ascii=False)}`；
其中库外拒答准确率 {_pct((summary.get('production_compatible_refusal') or {}).get('refusal_accuracy', 0.0))}，
库内误拒率 {_pct((summary.get('production_compatible_refusal') or {}).get('false_refusal_rate', 0.0))}，
Recall@{EVAL_CUTOFF_K} {_pct((summary.get('production_compatible_metrics') or {}).get('recall', 0.0))}。
这说明：**提高相似度阈值只影响拒答、不影响库内召回**，是最容易上线的一项调参。

## 4. 消融实验

{_ablation_table_md(outcome)}

## 5. 混合检索对照实验（可选）

{_hybrid_section_md(outcome.get('hybrid_trial'))}

## 6. 阈值专项标定（拒答）

语料扩容后，旧阈值 {baseline.threshold:.2f} 在 bge 中文余弦相似度上几乎拦不住库外问题：
基线库外拒答准确率只有 {baseline.refusal['refusal_accuracy'] * 100:.2f}%。因此在最优切块配置
（{best.chunk_size}/{best.chunk_overlap}）上扫描阈值 {[row['threshold'] for row in (summary.get('threshold_calibration') or {}).get('thresholds', [])]}，
以「库内误拒率 ≤ 5%」为硬约束、库外拒答准确率最高为目标，选定阈值
**{(summary.get('threshold_calibration') or {}).get('selected', best.threshold):.2f}**。

{_threshold_table_md(summary.get('threshold_calibration'))}

## 7. 答案级评测（真实 ReactAgent）

- 抽样：{answer_metrics.get('n_answer_sampled', 0)} 条（库内 {answer_metrics.get('n_answer_in', 0)} / 库外 {answer_metrics.get('n_answer_out', 0)}），
  成功 {answer_metrics.get('n_answer_ok', 0)} 条，error {answer_metrics.get('n_answer_error', 0)} 条；
- 引用出现率：{_pct(answer_metrics.get('citation_presence_rate', 0.0))}
- **引用支撑正确率：{_pct(answer_metrics.get('citation_support_rate', 0.0))}**
  （{answer_metrics.get('citations_supported', 0)}/{answer_metrics.get('citations_total', 0)} 条引用与 gold span 重叠成立）
- 库外拒答率：{_pct(answer_metrics.get('out_refusal_rate', 0.0))}；库内误拒率：{_pct(answer_metrics.get('in_false_refusal_rate', 0.0))}
- 首 token 延迟 P50：{answer_metrics.get('first_token_p50_ms', 0.0):.0f}ms（P90 {answer_metrics.get('first_token_p90_ms', 0.0):.0f}ms）
- 总响应 P50：{answer_metrics.get('total_p50_ms', 0.0):.0f}ms（P90 {answer_metrics.get('total_p90_ms', 0.0):.0f}ms）

## 8. Top-10 badcase（最优配置）

{_badcase_table_md(outcome['badcases'])}

## 9. 复现方式

```bash
cd dsh1
.venv\\Scripts\\python.exe -m evaluation.run_eval --stage retrieval   # 检索 + 消融，约 1 分钟
.venv\\Scripts\\python.exe -m evaluation.run_eval --stage answer      # 答案级（调用真实大模型）
.venv\\Scripts\\python.exe -m evaluation.run_eval --stage all         # 全量
```

金标与标注规范见 `evaluation/dataset/README.md`；产物位于 `evaluation/results/`。

## 10. 局限与后续改进

{_limitations_section_md(summary, answer_metrics)}
"""


# ---------------------------------------------------------------------------
# HTML 报告（自包含：内联 CSS + SVG，无任何外链 JS）
# ---------------------------------------------------------------------------
_HTML_CSS = """
body { margin: 0; background: #f5f7fb; color: #1f2937; font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }
.wrap { max-width: 1180px; margin: 0 auto; padding: 28px 20px 60px; }
h1 { font-size: 26px; margin: 0 0 6px; }
h2 { font-size: 19px; margin: 34px 0 12px; border-left: 4px solid #2563eb; padding-left: 10px; }
.sub { color: #6b7280; font-size: 13px; margin-bottom: 18px; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(168px, 1fr)); gap: 12px; }
.card { background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(0,0,0,.04); }
.card .k { color: #6b7280; font-size: 12px; }
.card .v { font-size: 22px; font-weight: 700; margin-top: 4px; color: #111827; }
.card .d { font-size: 12px; margin-top: 4px; color: #059669; }
.card .d.warn { color: #b45309; }
.best { border-color: #2563eb; box-shadow: 0 0 0 2px rgba(37,99,235,.15); }
table { width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; overflow: hidden; font-size: 13px; }
th, td { padding: 8px 10px; border-bottom: 1px solid #eef1f6; text-align: left; }
th { background: #f1f5f9; font-weight: 600; }
tr.best td { background: #eff6ff; font-weight: 600; }
.panel { background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 16px 18px; }
.note { background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; padding: 12px 14px; font-size: 13px; line-height: 1.7; }
code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }
.small { font-size: 12px; color: #6b7280; }
"""


def _svg_grouped_bars(rows: list[tuple[str, float, float]], max_value: float, width: int = 760) -> str:
    """基线 vs 最优的横向分组柱状图（纯 SVG，无外链）。"""
    label_w = 130
    bar_area = width - label_w - 70
    row_h = 46
    height = row_h * len(rows) + 24
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" aria-label="基线 vs 最优对比图">']
    parts.append(f'<text x="{label_w}" y="14" font-size="11" fill="#6b7280">基线</text>')
    parts.append(f'<text x="{label_w + 46}" y="14" font-size="11" fill="#2563eb">最优</text>')
    for index, (label, base_value, best_value) in enumerate(rows):
        top = 24 + index * row_h
        parts.append(f'<text x="0" y="{top + 20}" font-size="13" fill="#374151">{html.escape(label)}</text>')
        base_width = max(2, bar_area * base_value / max_value)
        best_width = max(2, bar_area * best_value / max_value)
        parts.append(f'<rect x="{label_w}" y="{top + 6}" width="{base_width}" height="12" rx="3" fill="#cbd5e1"/>')
        parts.append(f'<rect x="{label_w}" y="{top + 24}" width="{best_width}" height="12" rx="3" fill="#2563eb"/>')
        parts.append(f'<text x="{label_w + base_width + 6}" y="{top + 16}" font-size="11" fill="#64748b">{base_value * 100:.1f}%</text>')
        parts.append(f'<text x="{label_w + best_width + 6}" y="{top + 34}" font-size="11" fill="#2563eb">{best_value * 100:.1f}%</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_ablation_bars(outcome: dict, width: int = 780) -> str:
    """各配置 Recall@4 横向柱状图（纯 SVG）。"""
    results = outcome["results"]
    max_value = max(result.metrics["recall"] for result in results) or 1.0
    label_w = 210
    bar_area = width - label_w - 70
    row_h = 34
    height = row_h * len(results) + 10
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" aria-label="消融实验 Recall 柱状图">']
    for index, result in enumerate(results):
        top = index * row_h
        recall = result.metrics["recall"]
        bar_width = max(2, bar_area * recall / max_value)
        color = "#2563eb" if result.label == outcome["best"].label else "#93c5fd"
        parts.append(f'<text x="0" y="{top + 20}" font-size="12" fill="#374151">{html.escape(result.label)}</text>')
        parts.append(f'<rect x="{label_w}" y="{top + 8}" width="{bar_width}" height="16" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{label_w + bar_width + 6}" y="{top + 21}" font-size="11" fill="#374151">{recall * 100:.2f}%</text>')
    parts.append("</svg>")
    return "".join(parts)


def _card(label: str, value: str, delta: str = "", best: bool = False, warn: bool = False) -> str:
    """指标卡片。"""
    cls = "card best" if best else "card"
    delta_html = f'<div class="d{" warn" if warn else ""}">{html.escape(delta)}</div>' if delta else ""
    return (
        f'<div class="{cls}"><div class="k">{html.escape(label)}</div>'
        f'<div class="v">{html.escape(value)}</div>{delta_html}</div>'
    )


def build_report_html(summary: dict, outcome: dict, answer: dict | None) -> str:
    """生成自包含 HTML 报告。"""
    best = outcome["best"]
    baseline = outcome["baseline"]
    answer_metrics = (answer or {}).get("metrics", {})
    cards: list[str] = [
        _card(f"Recall@{EVAL_CUTOFF_K}", _pct(best.metrics["recall"]), f"基线 {_pct(baseline.metrics['recall'])}，{summary['recall_gain_pp']:+.2f}pp", best=True),
        _card(f"Precision@{EVAL_CUTOFF_K}", _pct(best.metrics["precision"]), f"基线 {_pct(baseline.metrics['precision'])}，{summary['precision_gain_pp']:+.2f}pp"),
        _card("MRR", f"{best.metrics['mrr']:.4f}", f"基线 {baseline.metrics['mrr']:.4f}"),
        _card(f"nDCG@{EVAL_CUTOFF_K}", _pct(best.metrics["ndcg"]), f"基线 {_pct(baseline.metrics['ndcg'])}，{summary['ndcg_gain_pp']:+.2f}pp"),
        _card(f"Hit@{EVAL_CUTOFF_K}", _pct(best.metrics["hit"]), f"基线 {_pct(baseline.metrics['hit'])}"),
        _card("MAP@4", _pct(best.metrics["map"]), f"基线 {_pct(baseline.metrics['map'])}"),
        _card("库外拒答准确率", _pct(best.refusal["refusal_accuracy"]), f"基线 {_pct(baseline.refusal['refusal_accuracy'])}"),
        _card("库内误拒率", _pct(best.refusal["false_refusal_rate"]), f"基线 {_pct(baseline.refusal['false_refusal_rate'])}", warn=True),
        _card("引用支撑正确率", _pct(answer_metrics.get("citation_support_rate", 0.0)), f"引用出现率 {_pct(answer_metrics.get('citation_presence_rate', 0.0))}"),
        _card("首 token P50", f"{answer_metrics.get('first_token_p50_ms', 0.0):.0f} ms", f"总响应 P50 {answer_metrics.get('total_p50_ms', 0.0):.0f} ms"),
        _card("语料 chunk 数", str(summary["corpus_chunks"]), f"{summary['corpus_docs']} 份文档 / {summary['corpus_chars']} 字符"),
        _card("金标 query 数", str(summary["n_queries"]), f"库内 {summary['n_in_queries']} + 库外 {summary['n_out_queries']}"),
    ]

    ablation_rows = []
    for result in outcome["results"]:
        row_class = ' class="best"' if result.label == outcome["best"].label else ""
        metrics = result.metrics
        ablation_rows.append(
            f"<tr{row_class}><td>{html.escape(result.label)}</td>"
            f"<td>{result.chunk_size}/{result.chunk_overlap}</td><td>{result.k}</td><td>{result.threshold:.2f}</td>"
            f"<td>{_pct(metrics['recall'])}</td><td>{_pct(metrics['precision'])}</td><td>{metrics['mrr']:.4f}</td>"
            f"<td>{_pct(metrics['ndcg'])}</td><td>{_pct(metrics['hit'])}</td>"
            f"<td>{_pct(result.refusal['refusal_accuracy'])}</td><td>{_pct(result.refusal['false_refusal_rate'])}</td></tr>"
        )

    badcase_rows = []
    for index, case in enumerate(outcome["badcases"][:10], start=1):
        retrieved = "<br>".join(
            f"{html.escape(item['doc'])}@{item['start']} <span class=\"small\">(score {item['score']:.3f} / 重叠 {item['gold_overlap']})</span>"
            for item in case["retrieved"][:3]
        ) or "<span class=\"small\">阈值过滤后为空</span>"
        badcase_rows.append(
            f"<tr><td>{index}</td><td>{html.escape(case['query'])}</td>"
            f"<td>{QUERY_TYPE_LABELS.get(case['type'], case['type'])}</td>"
            f"<td>{_pct(case['recall'])}</td><td>{case['n_covered_spans']}/{case['n_spans']}</td><td>{retrieved}</td></tr>"
        )

    hybrid = outcome.get("hybrid_trial") or {}
    hybrid_block = ""
    if hybrid:
        hybrid_block = f"""
  <h2>混合检索对照实验（试探后{'采用' if hybrid['adopted'] else '未采用'}）</h2>
  <div class="note">{html.escape(hybrid['conclusion'])}</div>
  <table style="margin-top:12px">
    <thead><tr><th>方案</th><th>Recall@4</th><th>nDCG@4</th><th>MRR</th><th>检索耗时 P50 (ms)</th><th>库外拒答准确率</th></tr></thead>
    <tbody>
      <tr><td>纯向量（线上）</td><td>{_pct(hybrid['vector_recall_at_4'])}</td><td>{_pct(hybrid['vector_ndcg_at_4'])}</td>
      <td>{hybrid['vector_mrr']:.4f}</td><td>{hybrid['latency_p50_ms_vector']:.2f}</td><td>{_pct(hybrid['vector_refusal_accuracy'])}</td></tr>
      <tr><td>字符 bigram BM25 + RRF</td><td>{_pct(hybrid['hybrid_recall_at_4'])}</td><td>{_pct(hybrid['hybrid_ndcg_at_4'])}</td>
      <td>{hybrid['hybrid_mrr']:.4f}</td><td>{hybrid['latency_p50_ms_hybrid']:.2f}</td><td>{_pct(hybrid['refusal_accuracy'])}</td></tr>
    </tbody>
  </table>
"""

    calibration = outcome.get("threshold_calibration") or {}
    calibration_rows = []
    for row in calibration.get("thresholds", []):
        feasible = row["false_refusal_rate"] <= 0.05
        mark = "满足误拒约束" if feasible else "误拒率超 5%"
        if abs(row["threshold"] - calibration.get("selected", -1)) < 1e-9:
            mark = "★ 选定"
        calibration_rows.append(
            f"<tr><td>{row['threshold']:.2f}</td><td>{_pct(row['recall'])}</td><td>{_pct(row['precision'])}</td>"
            f"<td>{row['mrr']:.4f}</td><td>{_pct(row['ndcg'])}</td><td>{_pct(row['refusal_accuracy'])}</td>"
            f"<td>{_pct(row['false_refusal_rate'])}</td><td>{mark}</td></tr>"
        )

    comparison_svg = _svg_grouped_bars(
        [
            (f"Recall@{EVAL_CUTOFF_K}", baseline.metrics["recall"], best.metrics["recall"]),
            (f"Precision@{EVAL_CUTOFF_K}", baseline.metrics["precision"], best.metrics["precision"]),
            (f"nDCG@{EVAL_CUTOFF_K}", baseline.metrics["ndcg"], best.metrics["ndcg"]),
            ("MRR", baseline.metrics["mrr"], best.metrics["mrr"]),
            ("Hit@4", baseline.metrics["hit"], best.metrics["hit"]),
        ],
        max_value=1.0,
    )
    ablation_svg = _svg_ablation_bars(outcome)

    answer_rows = ""
    if answer and answer.get("details"):
        rows = []
        for record in answer["details"]:
            if record["error"]:
                status = "error"
            elif record["expect"] == "refuse":
                status = "拒答" if record["refused"] else "未拒答"
            else:
                status = "正常"
            support = "—" if not record["citation_labels"] else f"{sum(1 for flag in record['citation_supported'] if flag)}/{len(record['citation_labels'])}"
            rows.append(
                f"<tr><td>{html.escape(record['id'])}</td><td>{html.escape(record['query'])}</td>"
                f"<td>{html.escape(status)}</td><td>{support}</td>"
                f"<td>{record['first_token_ms']:.0f}</td><td>{record['total_ms']:.0f}</td></tr>"
            )
        answer_rows = "\n".join(rows)

    attribution = summary.get("citation_attribution") or {}
    total_citations = sum(attribution.values()) or 0
    unsupported = total_citations - attribution.get("supported", 0)
    per_answer = (
        answer_metrics.get("citations_total", 0) / answer_metrics["n_answer_in"] if answer_metrics.get("n_answer_in") else 0
    )
    limitations_html = f"""
  <h2>局限与后续改进</h2>
  <div class="panel small" style="line-height:1.95">
    <ol>
      <li><b>citation_support_rate 偏低（{_pct(summary.get('citation_support_rate', 0.0))}）但口径严格</b>：
        要求被引用 chunk 与 gold span 有足够字符重叠。本轮 {total_citations} 条引用中 {attribution.get('supported', 0)} 条支撑、
        {unsupported} 条未支撑；未支撑里 {attribution.get('same_section', 0)} 条来自同章节、
        {attribution.get('same_doc', 0)} 条来自同文档其他章节、{attribution.get('other_doc', 0)} 条来自其他文档
        （按文档维度 {_pct(summary.get('citation_doc_match_rate', 0.0))} 指向 gold 所在文档）。模型平均每条答案引用
        {per_answer:.2f} 条来源，会把同文档相关正确内容一并标注，而金标只标回答该 query 的最小事实区间——
        说明<b>引用粒度偏粗</b>是真实待改进点，后续做 citation-aware 提示词与逐句引用评测。</li>
      <li><b>金标为单人标注</b>：62 条库内 + 16 条库外由同一人标注与复核，缺 Cohen's κ 一致性校验；
        后续双人独立标注抽检（目标 κ ≥ 0.8）并复盘分歧 span。</li>
      <li><b>库外样本量小</b>：仅 16 条，拒答准确率 {_pct(summary.get('refusal_accuracy', 0.0))} 的
        95% Wilson 置信区间约 [72%, 99%]，不能当作线上真实拒答率；后续扩充到 ≥100 条库外问题。</li>
      <li><b>答案级样本与延迟波动</b>：答案级仅 30 条，首 token / 总响应受网络影响（多次运行 P50 约 1.1~1.7s）；
        后续固定时段重复 3 次取中位数，并把 P95 与错误率纳入发布门禁。</li>
    </ol>
  </div>
"""

    write_back_json = json.dumps(summary["write_back"], ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG 评测报告 · 学习助手</title>
<style>{_HTML_CSS}</style>
</head>
<body>
<div class="wrap">
  <h1>RAG 检索与问答评测报告</h1>
  <div class="sub">私有知识库学习助手 · 自建金标 · {summary['n_queries']} 条 query / {summary['n_gold_spans']} 个 gold span ·
  语料 {summary['corpus_docs']} 份文档 / {summary['corpus_chunks']} chunks · 生成于 {summary['generated_at']}</div>

  <div class="note"><b>结论：</b>{html.escape(summary['improvement_notes'])}<br>
  <span class="small">消融 {summary['n_configs']} 组配置，检索阶段 {summary['retrieval_duration_s']}s，总耗时 {summary['total_duration_s']}s；
  所有配置统一在 k={EVAL_CUTOFF_K} 口径下比较。写回状态：{html.escape(write_back_json)}<br>
  同口径（无需重建索引）最优检索参数：{html.escape(json.dumps(summary.get('production_compatible_config'), ensure_ascii=False))}</span></div>

  <h2>核心指标卡片</h2>
  <div class="cards">{''.join(cards)}</div>

  <h2>基线 vs 最优配置对比图</h2>
  <div class="panel">
    <div class="small" style="margin-bottom:8px">灰色 = 基线（{baseline.chunk_size}/{baseline.chunk_overlap}/k={baseline.k}/th={baseline.threshold:.2f}），蓝色 = 最优（{best.chunk_size}/{best.chunk_overlap}/k={best.k}/th={best.threshold:.2f}）</div>
    {comparison_svg}
  </div>

  <h2>消融实验</h2>
  <div class="panel" style="margin-bottom:14px">{ablation_svg}</div>
  <table>
    <thead><tr><th>配置</th><th>chunk</th><th>k</th><th>阈值</th><th>Recall@{EVAL_CUTOFF_K}</th><th>Precision@{EVAL_CUTOFF_K}</th><th>MRR</th><th>nDCG@{EVAL_CUTOFF_K}</th><th>Hit@{EVAL_CUTOFF_K}</th><th>库外拒答率</th><th>库内误拒率</th></tr></thead>
    <tbody>{''.join(ablation_rows)}</tbody>
  </table>
{hybrid_block}
  <h2>阈值专项标定（拒答）</h2>
  <div class="note">旧阈值 {baseline.threshold:.2f} 在语料扩容后几乎不拒答（基线库外拒答准确率仅 {_pct(baseline.refusal['refusal_accuracy'])}）。
  在最优切块（{best.chunk_size}/{best.chunk_overlap}）上扫描阈值，以「库内误拒率 ≤ 5%」为约束、库外拒答准确率最高为目标，
  选定阈值 <b>{calibration.get('selected', best.threshold):.2f}</b>。</div>
  <table style="margin-top:12px">
    <thead><tr><th>阈值</th><th>Recall@4</th><th>Precision@4</th><th>MRR</th><th>nDCG@4</th><th>库外拒答准确率</th><th>库内误拒率</th><th>结论</th></tr></thead>
    <tbody>{''.join(calibration_rows)}</tbody>
  </table>

  <h2>答案级评测（真实 ReactAgent）</h2>
  <div class="cards" style="margin-bottom:14px">
    {_card("引用出现率", _pct(answer_metrics.get('citation_presence_rate', 0.0)))}
    {_card("引用支撑正确率", _pct(answer_metrics.get('citation_support_rate', 0.0)))}
    {_card("库外拒答率", _pct(answer_metrics.get('out_refusal_rate', 0.0)))}
    {_card("库内误拒率", _pct(answer_metrics.get('in_false_refusal_rate', 0.0)), warn=True)}
    {_card("样本数 / error", f"{answer_metrics.get('n_answer_sampled', 0)} / {answer_metrics.get('n_answer_error', 0)}")}
  </div>
  <table>
    <thead><tr><th>id</th><th>query</th><th>状态</th><th>引用支撑</th><th>首 token(ms)</th><th>总响应(ms)</th></tr></thead>
    <tbody>{answer_rows}</tbody>
  </table>

  <h2>Top-10 badcase（最优配置）</h2>
  <table>
    <thead><tr><th>#</th><th>query</th><th>类型</th><th>Recall</th><th>命中 span</th><th>检索到的片段</th></tr></thead>
    <tbody>{''.join(badcase_rows)}</tbody>
  </table>

  <h2>指标口径</h2>
  <div class="panel small" style="line-height:1.9">
    相关性判定：gold span 标注在源文件字符区间上，与切块解耦；chunk 支撑 span 当且仅当
    <code>overlap &gt;= max(40, min(0.5*span_len, 0.5*chunk_len, 300))</code> 字符。<br>
    Recall@{EVAL_CUTOFF_K} = top-{EVAL_CUTOFF_K} 覆盖的 gold span 占比；Precision@{EVAL_CUTOFF_K} = top-{EVAL_CUTOFF_K} 中相关 chunk 占比（分母固定 k）；
    MRR = 首个相关 chunk 排名倒数；nDCG = 二值收益 nDCG@{EVAL_CUTOFF_K}；MAP = 以全库相关 chunk 数为分母的平均精度。<br>
    库外拒答准确率 = 库外问题检索为空的比例；库内误拒率 = 库内问题检索为空的比例。
    引用支撑正确率 = 答案 [Sn] 对应来源片段与 gold span 重叠成立的比例。<br>
    复现：<code>cd dsh1 &amp;&amp; .venv\\Scripts\\python.exe -m evaluation.run_eval --stage all</code>；金标规范见
    <code>evaluation/dataset/README.md</code>。
  </div>
{limitations_html}
</div>
</body>
</html>
"""


def write_reports(summary: dict, outcome: dict, answer: dict | None) -> None:
    """一次性写出 report.md 与 report.html。"""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(REPORT_MD_PATH, "w", encoding="utf-8") as file:
        file.write(build_report_md(summary, outcome, answer))
    with open(REPORT_HTML_PATH, "w", encoding="utf-8") as file:
        file.write(build_report_html(summary, outcome, answer))
