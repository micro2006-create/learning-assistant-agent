"""金标测试集读取与校验。

数据格式（evaluation/dataset/gold_queries.jsonl，每行一个 JSON）：
{
  "id": "q001",
  "query": "用户提问文本",
  "type": "fact|colloquial|synonym|multihop|summary",
  "gold_spans": [{"doc": "统计学习方法笔记.txt", "start": 123, "end": 456, "note": "该区间原文回答了什么"}],
  "expect": "answer|refuse"
}

- 库内问题的 gold_spans 至少一条；库外问题 expect="refuse" 且 gold_spans=[]；
- txt 用源文件字符区间（Python 字符串下标，含 start 不含 end）；
- pdf 若无法稳定标注字符区间，可用 {"doc": "...pdf", "page": 3} 按页匹配。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from evaluation.config import DATASET_PATH
from evaluation.corpus import CorpusFile
from utils.logger_handler import logger

# 五类库内问题的中文名（报告与分层抽样使用）
QUERY_TYPE_LABELS: dict[str, str] = {
    "fact": "单点事实",
    "colloquial": "口语化改写",
    "synonym": "同义术语",
    "multihop": "跨文档多跳",
    "summary": "章节总结",
}
IN_CORPUS_TYPES: tuple[str, ...] = tuple(QUERY_TYPE_LABELS)
EXPECT_ANSWER = "answer"
EXPECT_REFUSE = "refuse"


@dataclass(frozen=True)
class GoldSpan:
    """金标区间：doc 为 data/ 下文件名；page>0 表示按页匹配（pdf）。"""

    doc: str
    start: int = -1
    end: int = -1
    note: str = ""
    page: int = 0

    @property
    def is_page_span(self) -> bool:
        return self.page > 0

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)


@dataclass(frozen=True)
class QueryItem:
    """一条评测问题。"""

    id: str
    query: str
    type: str
    expect: str
    gold_spans: tuple[GoldSpan, ...] = field(default_factory=tuple)

    @property
    def is_refuse(self) -> bool:
        return self.expect == EXPECT_REFUSE


def load_queries(path: str = DATASET_PATH) -> list[QueryItem]:
    """读取 JSONL 金标，保持文件顺序（便于复现）。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"金标测试集不存在：{path}（请先运行 python -m evaluation.tools.build_gold）")
    items: list[QueryItem] = []
    with open(path, "r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"金标第 {line_no} 行不是合法 JSON：{exc}") from exc
            spans = tuple(
                GoldSpan(
                    doc=str(span["doc"]),
                    start=int(span.get("start", -1)),
                    end=int(span.get("end", -1)),
                    note=str(span.get("note", "")),
                    page=int(span.get("page", 0) or 0),
                )
                for span in row.get("gold_spans", [])
            )
            items.append(
                QueryItem(
                    id=str(row["id"]),
                    query=str(row["query"]),
                    type=str(row["type"]),
                    expect=str(row.get("expect", EXPECT_ANSWER)),
                    gold_spans=spans,
                )
            )
    return items


def dataset_stats(queries: list[QueryItem]) -> dict:
    """统计条数与类型分布，写入 summary.json。"""
    type_counts: dict[str, int] = {}
    for item in queries:
        type_counts[item.type] = type_counts.get(item.type, 0) + 1
    in_corpus = sum(1 for item in queries if not item.is_refuse)
    out_corpus = len(queries) - in_corpus
    return {
        "n_queries": len(queries),
        "n_in_queries": in_corpus,
        "n_out_queries": out_corpus,
        "n_gold_spans": sum(len(item.gold_spans) for item in queries),
        "query_type_counts": type_counts,
    }


def validate_queries(queries: list[QueryItem], corpus: list[CorpusFile]) -> list[str]:
    """校验金标：区间必须落在真实文档内、类型合法、expect 与 gold_spans 自洽。"""
    errors: list[str] = []
    seen: set[str] = set()
    doc_chars = {item.name: item.chars for item in corpus}
    txt_end = {}
    page_end = {}
    for corpus_file in corpus:
        pages = {int((doc.metadata or {}).get("page", 0) or 0): len(doc.page_content) for doc in corpus_file.documents}
        page_end[corpus_file.name] = pages
        txt_end[corpus_file.name] = sum(pages.values())

    for item in queries:
        if item.id in seen:
            errors.append(f"{item.id}: id 重复")
        seen.add(item.id)
        if not item.query.strip():
            errors.append(f"{item.id}: query 为空")
        if item.type not in IN_CORPUS_TYPES and not item.is_refuse:
            errors.append(f"{item.id}: 未知 type={item.type}")
        if item.is_refuse:
            if item.gold_spans:
                errors.append(f"{item.id}: expect=refuse 但 gold_spans 非空")
            continue
        if not item.gold_spans:
            errors.append(f"{item.id}: 库内问题缺少 gold_spans")
        for span in item.gold_spans:
            if span.doc not in doc_chars:
                errors.append(f"{item.id}: gold span 指向不存在的文档 {span.doc}")
                continue
            if span.is_page_span:
                if span.page not in page_end[span.doc]:
                    errors.append(f"{item.id}: {span.doc} 不存在第 {span.page} 页")
                continue
            if span.start < 0 or span.end <= span.start:
                errors.append(f"{item.id}: 非法字符区间 {span.start}-{span.end}（{span.doc}）")
                continue
            if span.end > txt_end[span.doc]:
                errors.append(f"{item.id}: 区间超出文档长度 {span.doc} ({span.end}>{txt_end[span.doc]})")
            if span.length < 30:
                errors.append(f"{item.id}: gold span 仅 {span.length} 字符，过短易导致判定不稳定")
    if errors:
        logger.error("[金标校验]发现 %s 个问题", len(errors))
    return errors
