"""评测中台命令行入口（在 dsh1 根目录运行）。

用法：
    .venv\\Scripts\\python.exe -m evaluation.run_eval --stage retrieval   # 检索 + 消融（离线，约 1 分钟）
    .venv\\Scripts\\python.exe -m evaluation.run_eval --stage answer      # 检索 + 答案级（调用真实大模型）
    .venv\\Scripts\\python.exe -m evaluation.run_eval --stage all         # 全量

产物：
    evaluation/results/summary.json         扁平指标（简历/看板可直接读取）
    evaluation/results/ablation.json        9 组配置的完整指标 + Top-10 badcase
    evaluation/results/answer_details.json  答案级逐条明细（仅 stage=answer/all 生成）
    evaluation/results/report.md            人读报告
    evaluation/results/report.html          自包含报告（内联 CSS/SVG，无外链 JS）
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time

from evaluation.answer_eval import run_answer_stage
from evaluation.config import (
    ANSWER_DETAILS_PATH,
    BASELINE,
    DATASET_PATH,
    PRODUCTION_REBUILD_PATH,
    RESULTS_DIR,
)
from evaluation.corpus import load_corpus
from evaluation.dataset import dataset_stats, load_queries, validate_queries
from evaluation.report import build_summary, write_answer_details, write_reports, write_summary_and_ablation
from evaluation.retrieval_eval import run_retrieval_stage
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


def _load_json(path: str) -> dict | None:
    """读取 JSON 产物；不存在返回 None。"""
    import json

    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _read_production_settings() -> dict:
    """读取当前 config/chroma.yml 的线上切块与检索参数。"""
    import yaml

    with open(get_abs_path("config/chroma.yml"), "r", encoding="utf-8") as file:
        content = yaml.safe_load(file) or {}
    return {
        "chunk_size": int(content["chunk_size"]),
        "chunk_overlap": int(content["chunk_overlap"]),
        "k": int(content["k"]),
        "threshold": float(content["score_threshold"]),
    }


def _config_params(result) -> dict:
    """把配置对象转成可比较的参数字典。"""
    return {
        "chunk_size": int(result.chunk_size),
        "chunk_overlap": int(result.chunk_overlap),
        "k": int(result.k),
        "threshold": round(float(result.threshold), 2),
    }


def _write_config_params(params: dict) -> dict[str, object]:
    """把参数写回 config/chroma.yml（保留注释），返回实际改动。"""
    path = get_abs_path("config/chroma.yml")
    with open(path, "r", encoding="utf-8") as file:
        content = file.read()
    changed: dict[str, object] = {}
    mapping = {
        "chunk_size": params["chunk_size"],
        "chunk_overlap": params["chunk_overlap"],
        "k": params["k"],
        "score_threshold": round(float(params["threshold"]), 2),
    }
    for key, value in mapping.items():
        text_value = f"{value:g}" if isinstance(value, float) else str(value)
        new_content, count = re.subn(rf"(?m)^{key}:\s*.*$", f"{key}: {text_value}", content)
        if count == 0:
            raise ValueError(f"未在 config/chroma.yml 中找到 {key}")
        if new_content != content:
            changed[key] = value
            content = new_content
    if changed:
        with open(path, "w", encoding="utf-8", newline="\n") as file:
            file.write(content)
        logger.info("[回写]已更新 config/chroma.yml：%s", changed)
    return changed


def _maybe_write_back(best, production_compatible) -> dict:
    """汇总线上回写状态。

    判定顺序：
    1. 若已有生产重建记录且 applied_config 与本次最优一致、线上配置也一致 → written=true（已重建落地）；
    2. 若线上配置已等于最优 → written=true（无需再改）；
    3. 若最优与线上切块口径一致、只差检索期参数 → 直接改 config/chroma.yml 并 written=true；
    4. 否则说明最优配置需要重建索引 → 不回写，提示运行 tools/apply_production_config.py。
    """
    best_params = _config_params(best)
    current = _read_production_settings()
    current_params = {
        "chunk_size": current["chunk_size"],
        "chunk_overlap": current["chunk_overlap"],
        "k": current["k"],
        "threshold": round(current["threshold"], 2),
    }
    rebuild = _load_json(PRODUCTION_REBUILD_PATH)
    recommended = {
        "k": int(production_compatible.k),
        "score_threshold": float(production_compatible.threshold),
        "note": "若暂不重建索引，可先只改 k / score_threshold 获得部分收益（同切块口径）",
    }

    if rebuild and rebuild.get("applied_config") == best_params and current_params == best_params:
        applied = rebuild.get("applied_config") or {}
        changed = rebuild.get("changed") or {
            "chunk_size": applied.get("chunk_size"),
            "chunk_overlap": applied.get("chunk_overlap"),
            "k": applied.get("k"),
            "score_threshold": applied.get("threshold"),
        }
        changed = {key: value for key, value in changed.items() if value is not None}
        return {
            "written": True,
            "needs_rebuild": False,
            "already_applied": True,
            "changed": changed,
            "production_chunks": rebuild.get("production_chunks"),
            "backup_path": rebuild.get("backup_path"),
            "rebuilt_at": rebuild.get("generated_at"),
            "reason": "已回写生产配置并重建索引（见 evaluation/results/production_rebuild.json）",
            "recommended_retrieval_params": recommended,
        }
    if current_params == best_params:
        return {
            "written": True,
            "needs_rebuild": False,
            "already_applied": True,
            "changed": {},
            "reason": "线上配置已与最优配置一致，无需再次回写",
            "recommended_retrieval_params": recommended,
        }
    only_retrieval = (
        best_params["chunk_size"] == current_params["chunk_size"]
        and best_params["chunk_overlap"] == current_params["chunk_overlap"]
    )
    if only_retrieval:
        changed = _write_config_params(best_params)
        return {
            "written": True,
            "needs_rebuild": False,
            "changed": changed,
            "reason": "仅调整检索期参数，已回写线上 config/chroma.yml",
            "recommended_retrieval_params": recommended,
        }
    return {
        "written": False,
        "needs_rebuild": True,
        "changed": {},
        "reason": (
            "最优配置改变了 chunk_size/chunk_overlap，需要重建索引；"
            "请运行 python -m evaluation.tools.apply_production_config 后再跑 --stage all"
        ),
        "recommended_retrieval_params": recommended,
    }


def _print_retrieval(outcome: dict) -> None:
    """在控制台打印消融表（中文可能因终端编码显示异常，最终以报告文件为准）。"""
    print("\n=== 检索阶段消融结果（统一 k=%s 口径）===" % BASELINE["k"])
    header = f"{'配置':<34}{'chunk':<11}{'k':<3}{'阈值':<6}{'Recall':<9}{'Prec':<9}{'MRR':<9}{'nDCG':<9}{'拒答准':<9}{'误拒':<8}"
    print(header)
    for result in outcome["results"]:
        print(
            f"{result.label:<34}{str(result.chunk_size) + '/' + str(result.chunk_overlap):<11}"
            f"{result.k:<3}{result.threshold:<6.2f}"
            f"{result.metrics['recall']:<9.4f}{result.metrics['precision']:<9.4f}"
            f"{result.metrics['mrr']:<9.4f}{result.metrics['ndcg']:<9.4f}"
            f"{result.refusal['refusal_accuracy']:<9.4f}{result.refusal['false_refusal_rate']:<8.4f}"
        )
    best, baseline = outcome["best"], outcome["baseline"]
    print(
        f"\n最优配置：{best.label}  Recall@{BASELINE['k']}={best.metrics['recall']:.4f}"
        f"（基线 {baseline.metrics['recall']:.4f}，{(best.metrics['recall'] - baseline.metrics['recall']) * 100:+.2f}pp）"
        f"；库外拒答准确率 {best.refusal['refusal_accuracy']:.4f}（基线 {baseline.refusal['refusal_accuracy']:.4f}）"
    )
    pc = outcome.get("production_compatible")
    if pc is not None:
        print(
            f"同口径（无需重建索引）最优检索参数：k={pc.k}，阈值={pc.threshold:.2f}"
            f"；库外拒答准确率 {pc.refusal['refusal_accuracy']:.4f}，Recall@{BASELINE['k']}={pc.metrics['recall']:.4f}"
        )
    print(f"语料：{outcome['corpus']['corpus_docs']} 份文档 / {outcome['corpus']['corpus_chunks']} chunks"
          f"；消融耗时 {outcome['duration_s']:.1f}s")


def main(argv: list[str] | None = None) -> int:
    """命令行主流程。"""
    parser = argparse.ArgumentParser(description="RAG 检索与问答评测中台")
    parser.add_argument(
        "--stage",
        choices=("retrieval", "answer", "all"),
        default="retrieval",
        help="retrieval=检索+消融；answer=检索+答案级；all=全量",
    )
    parser.add_argument("--no-write-back", action="store_true", help="只评测，不回写线上参数")
    args = parser.parse_args(argv)

    started = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    logger.info("[评测]加载语料：%s", get_abs_path("data"))
    corpus = load_corpus()
    if not corpus:
        print("错误：data/ 下没有可用语料，请先补充 txt/pdf 文件", file=sys.stderr)
        return 1

    logger.info("[评测]加载金标：%s", DATASET_PATH)
    queries = load_queries(DATASET_PATH)
    errors = validate_queries(queries, corpus)
    if errors:
        print("金标校验失败：", file=sys.stderr)
        for item in errors:
            print("  - " + item, file=sys.stderr)
        return 1
    stats = dataset_stats(queries)
    print(f"金标：{stats['n_queries']} 条（库内 {stats['n_in_queries']} / 库外 {stats['n_out_queries']}），"
          f"类型分布 {stats['query_type_counts']}")

    # ---------------- 检索 + 消融 ----------------
    outcome = run_retrieval_stage(queries, corpus)
    _print_retrieval(outcome)

    write_back = {"needs_rebuild": False, "written": False, "changed": {}, "reason": "未回写（参数与线上一致）"}
    if not args.no_write_back:
        write_back = _maybe_write_back(outcome["best"], outcome["production_compatible"])
    else:
        write_back = {"needs_rebuild": False, "written": False, "changed": {}, "reason": "已指定 --no-write-back，未回写"}

    # ---------------- 答案级（可选） ----------------
    answer = None
    if args.stage in ("answer", "all"):
        answer = run_answer_stage(queries, corpus)
        write_answer_details(answer)
        print("\n=== 答案级评测 ===")
        for key, value in answer["metrics"].items():
            print(f"  {key}: {value}")
    else:
        cached = _load_json(ANSWER_DETAILS_PATH)
        if cached and cached.get("metrics"):
            answer = cached
            print("\n（沿用已有 answer_details.json 的答案级指标；如需重跑请使用 --stage answer）")

    # ---------------- 汇总产物 ----------------
    summary = build_summary(outcome, stats, (answer or {}).get("metrics") if answer else None, dict(write_back),
                            total_duration_s=time.time() - started)
    write_summary_and_ablation(summary, outcome)
    write_reports(summary, outcome, answer)

    print("\n=== 产物 ===")
    for name in ("summary.json", "ablation.json", "report.md", "report.html"):
        print(f"  evaluation/results/{name}")
    print(f"\n完成，总耗时 {summary['total_duration_s']}s")
    print(f"Recall@{BASELINE['k']}={summary['recall_at_4']:.4f}（基线 {summary['recall_at_4_baseline']:.4f}，"
          f"{summary['recall_gain_pp']:+.2f}pp）；MRR={summary['mrr']:.4f}；"
          f"拒答准确率={summary['refusal_accuracy']:.4f}；误拒率={summary['false_refusal_rate']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
