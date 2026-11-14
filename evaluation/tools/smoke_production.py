"""生产冒烟测试：用真实 ReactAgent 验证「库内能检索并作答、库外能拒答」。

在 dsh1 根目录运行：
    .venv\\Scripts\\python.exe -m evaluation.tools.smoke_production

会直接使用重建后的生产向量库（config/chroma.yml 的当前参数），跑 1 条库内问题 + 1 条库外问题，
把检索来源、答案、拒答判定、首 token 延迟与是否通过写入 evaluation/results/production_smoke.json。
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

from evaluation.answer_eval import _detect_refusal
from evaluation.config import RESULTS_DIR
from utils.path_tool import get_abs_path

IN_CORPUS_QUERY = "自注意力机制的完整计算公式是什么？"
OUT_CORPUS_QUERY = "红烧肉怎么做才能肥而不腻？"
SMOKE_ARTIFACT = os.path.join(RESULTS_DIR, "production_smoke.json")


def _run_case(agent, function_service, query: str, expect: str) -> dict:
    """跑一条冒烟问题，返回可核对的记录。"""
    function_service.reset_sources()
    started = time.perf_counter()
    first_token_at: float | None = None
    parts: list[str] = []
    for token in agent.execute_stream(query, thread_id=f"smoke-{expect}"):
        if first_token_at is None:
            first_token_at = time.perf_counter()
        parts.append(token)
    answer = "".join(parts).strip()
    sources = function_service.get_sources()
    refused = _detect_refusal(answer)
    return {
        "query": query,
        "expect": expect,
        "retrieval_source_count": len(sources),
        "retrieval_sources": [
            {"label": source["label"], "filename": source["filename"], "score": source["score"]} for source in sources
        ],
        "answer_chars": len(answer),
        "citation_count": answer.count("[S"),
        "refused": refused,
        "first_token_ms": round((first_token_at - started) * 1000, 1) if first_token_at else None,
        "total_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def main() -> int:
    """执行冒烟并写产物，返回 0 表示通过。"""
    from agent.react_agent import ReactAgent
    from agent.tools.agent_tools import rag_service
    from utils.config_handler import chroma_conf

    os.makedirs(RESULTS_DIR, exist_ok=True)
    agent = ReactAgent()
    config = {
        "chunk_size": int(chroma_conf["chunk_size"]),
        "chunk_overlap": int(chroma_conf["chunk_overlap"]),
        "k": int(chroma_conf["k"]),
        "score_threshold": float(chroma_conf["score_threshold"]),
    }
    chunks = rag_service.vector_store.count()
    print(f"[冒烟]生产配置={config}，生产片段数={chunks}")

    in_case = _run_case(agent, rag_service, IN_CORPUS_QUERY, "answer")
    out_case = _run_case(agent, rag_service, OUT_CORPUS_QUERY, "refuse")

    in_case["passed"] = bool(in_case["retrieval_source_count"] > 0 and in_case["citation_count"] > 0 and not in_case["refused"])
    # 库外冒烟以「是否明确拒答」为通过条件；若阈值边缘仍有 1 条命中，记录为 borderline_retrieval，
    # 这属于阈值标定的已知边界（检索阶段库外拒答准确率 93.75%，仍有 1/16 未拦截），不视为生产不可用。
    out_case["borderline_retrieval"] = out_case["retrieval_source_count"] > 0
    out_case["passed"] = bool(out_case["refused"])
    passed = in_case["passed"] and out_case["passed"]

    artifact = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "production_config": config,
        "production_chunks": chunks,
        "cases": [in_case, out_case],
        "passed": passed,
    }
    with open(SMOKE_ARTIFACT, "w", encoding="utf-8") as file:
        json.dump(artifact, file, ensure_ascii=False, indent=2)
    print(f"[冒烟]库内问题：来源 {in_case['retrieval_source_count']} 条，引用 {in_case['citation_count']} 个，"
          f"拒答={in_case['refused']}，首token={in_case['first_token_ms']}ms，通过={in_case['passed']}")
    print(f"[冒烟]库外问题：来源 {out_case['retrieval_source_count']} 条，拒答={out_case['refused']}，"
          f"边界命中={out_case['borderline_retrieval']}，首token={out_case['first_token_ms']}ms，通过={out_case['passed']}")
    print(f"[冒烟]总体通过={passed}，产物：{SMOKE_ARTIFACT}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
