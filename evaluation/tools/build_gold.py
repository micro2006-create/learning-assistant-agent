"""金标构建工具：从语料抽取候选句 → 人工（half-automatic）编写 gold_spec → 生成 gold_queries.jsonl。

工作流（在 dsh1 根目录）：
1. `.venv\\Scripts\\python.exe -m evaluation.tools.build_gold --extract`
   从 data/ 的 txt 语料抽取候选句（每条带候选编号与字符区间），打印/写入 candidates.json；
2. 人工在 evaluation/dataset/gold_spec.jsonl 中逐条编写 query，并用候选编号引用真正回答该 query 的原文
   （refs 支持多组，每组对应一个 gold span；跨文档多跳就是两组来自不同文档的候选）；
3. `.venv\\Scripts\\python.exe -m evaluation.tools.build_gold`
   校验 refs 合法、区间可回查，展开成 gold_queries.jsonl（含真实字符区间），并统计类型分布。

这样 gold span 不是手抄字符下标，而是由「候选句编号 → 源文件偏移」确定性展开，
既保证标注真实可核对，也避免手工数错位置。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

from evaluation.config import DATASET_PATH, DATA_DIR
from evaluation.corpus import build_chunks, load_corpus
from evaluation.dataset import IN_CORPUS_TYPES, load_queries, validate_queries
from evaluation.metrics import chunk_relevant

# 章节标题：源文件使用【第X章 ...】/【X.Y ...】等中文方括号形式
HEADING_PATTERN = re.compile(r"【([^】]{2,40})】")
# 句末标点：候选句按这些符号切分
SENTENCE_ENDS = "。！？"
# 候选句长度范围（太短无法承载事实，太长不利于精确判定）
MIN_SENTENCE_CHARS = 50
MAX_SENTENCE_CHARS = 300
# 每节最多抽多少个候选句（按「具体性」排序，便于人工挑选）
CANDIDATES_PER_SECTION = 2
# 具体性打分关键词：含公式、数字、定义、流程、常见坑的句子优先
SPECIFIC_TERMS = (
    "=",
    "公式",
    "定义",
    "称为",
    "是指",
    "流程",
    "常见坑",
    "阈值",
    "复杂度",
    "概率",
    "%",
)


def _split_sections(text: str) -> list[dict]:
    """按【标题】切分章节，返回带字符区间的章节列表。"""
    matches = list(HEADING_PATTERN.finditer(text))
    sections: list[dict] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body_start = match.end()
        while body_start < end and text[body_start] in "\r\n":
            body_start += 1
        body_end = end
        while body_end > body_start and text[body_end - 1] in "\r\n \t":
            body_end -= 1
        sections.append(
            {
                "title": match.group(1).strip(),
                "start": body_start,
                "end": body_end,
                "text": text[body_start:body_end],
            }
        )
    return sections


def _split_sentences(body: str, base: int) -> list[tuple[int, int, str]]:
    """把章节正文切成分句，返回 (start, end, sentence) 列表（字符区间相对源文件）。"""
    sentences: list[tuple[int, int, str]] = []
    cursor = 0
    for match in re.finditer(f"[{SENTENCE_ENDS}]", body):
        end = match.end()
        raw = body[cursor:end]
        start = base + cursor
        cursor = end
        stripped = raw.strip()
        if not stripped:
            continue
        offset = raw.index(stripped[0]) if stripped[0] in raw else 0
        sentence_start = start + offset
        sentences.append((sentence_start, sentence_start + len(stripped), stripped))
    tail = body[cursor:].strip()
    if tail:
        offset = body.find(tail, cursor)
        sentences.append((base + offset, base + offset + len(tail), tail))
    return sentences


def _specificity(sentence: str) -> int:
    """候选句具体性打分：数字/公式/术语越多越适合作为金标。"""
    score = sum(2 for term in SPECIFIC_TERMS if term in sentence)
    score += min(4, len(re.findall(r"[0-9]", sentence)))
    score += min(3, len(re.findall(r"[A-Za-z]{2,}", sentence)))
    if 80 <= len(sentence) <= 200:
        score += 1
    return score


def extract_candidates() -> list[dict]:
    """抽取候选句：每份 txt 每个章节取具体性最高的若干句，按文档顺序编号。"""
    corpus = load_corpus()
    candidates: list[dict] = []
    for corpus_file in corpus:
        if not corpus_file.name.lower().endswith(".txt"):
            continue
        text = "\n".join(document.page_content for document in corpus_file.documents)
        for section in _split_sections(text):
            sentences = [item for item in _split_sentences(section["text"], section["start"])]
            scored = [
                (item, _specificity(item[2]))
                for item in sentences
                if MIN_SENTENCE_CHARS <= len(item[2]) <= MAX_SENTENCE_CHARS and "【" not in item[2]
            ]
            scored.sort(key=lambda pair: (-pair[1], pair[0][0]))
            picked = sorted(scored[:CANDIDATES_PER_SECTION], key=lambda pair: pair[0][0])
            for (start, end, sentence), _score in picked:
                candidates.append(
                    {
                        "id": f"C{len(candidates) + 1:04d}",
                        "doc": corpus_file.name,
                        "section": section["title"],
                        "start": start,
                        "end": end,
                        "text": sentence,
                    }
                )
    return candidates


def _build_dir() -> str:
    """中间标注文件目录（候选池与人工规格），保留用于审计 query ↔ 原文的对应关系。"""
    path = os.path.join(os.path.dirname(DATASET_PATH), "_build")
    os.makedirs(path, exist_ok=True)
    return path


def _write_candidates(candidates: list[dict]) -> str:
    """把候选句写入 evaluation/dataset/_build/candidates.json（供人工编写 gold_spec）。"""
    path = os.path.join(_build_dir(), "candidates.json")
    with open(path, "w", encoding="utf-8") as file:
        json.dump(candidates, file, ensure_ascii=False, indent=2)
    return path


def _load_spec() -> list[dict]:
    """读取人工编写的 gold_spec.jsonl。"""
    path = os.path.join(_build_dir(), "gold_spec.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"缺少人工标注文件：{path}")
    items: list[dict] = []
    with open(path, "r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"gold_spec 第 {line_no} 行非法 JSON：{exc}") from exc
    return items


def _resolve_spans(item: dict, candidates: dict[str, dict]) -> list[dict]:
    """把 refs（候选编号组）展开为真实字符区间；每组一个 gold span。"""
    spans: list[dict] = []
    ref_groups = item.get("refs") or []
    notes = item.get("notes") or []
    for group_index, group in enumerate(ref_groups):
        resolved = []
        for ref in group:
            if ref not in candidates:
                raise ValueError(f"{item.get('id')}: 未找到候选 {ref}")
            resolved.append(candidates[ref])
        docs = {candidate["doc"] for candidate in resolved}
        if len(docs) != 1:
            raise ValueError(f"{item.get('id')}: 同一 gold span 的候选来自多个文档 {sorted(docs)}")
        resolved.sort(key=lambda candidate: candidate["start"])
        start = resolved[0]["start"]
        end = resolved[-1]["end"]
        note = notes[group_index] if group_index < len(notes) else resolved[0]["text"][:60]
        spans.append(
            {
                "doc": resolved[0]["doc"],
                "start": int(start),
                "end": int(end),
                "note": str(note),
            }
        )
    return spans


def build_gold() -> list[dict]:
    """gold_spec.jsonl → gold_queries.jsonl，并做区间/类型/口径校验。"""
    candidates = {candidate["id"]: candidate for candidate in extract_candidates()}
    spec = _load_spec()
    rows: list[dict] = []
    for item in spec:
        refs = item.get("refs") or []
        expect = str(item.get("expect", "answer"))
        if expect == "refuse":
            if refs:
                raise ValueError(f"{item['id']}: 库外问题不应有 refs")
            spans: list[dict] = []
        else:
            if not refs:
                raise ValueError(f"{item['id']}: 库内问题缺少 refs")
            spans = _resolve_spans(item, candidates)
        rows.append(
            {
                "id": str(item["id"]),
                "query": str(item["query"]),
                "type": str(item["type"]),
                "gold_spans": spans,
                "expect": expect,
            }
        )

    with open(DATASET_PATH, "w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    queries = load_queries(DATASET_PATH)
    corpus = load_corpus()
    errors = validate_queries(queries, corpus)
    if errors:
        raise ValueError("金标校验失败：\n" + "\n".join(errors))

    # 校验每个 gold span 在 300/500/800 三档切块下都能映射到至少一个 chunk
    for chunk_size, overlap in ((300, 56), (500, 94), (800, 150)):
        chunks = build_chunks(corpus, chunk_size, overlap)
        for item in queries:
            if item.is_refuse:
                continue
            for span in item.gold_spans:
                if span.is_page_span:
                    continue
                if not any(chunk_relevant(chunk, (span,)) for chunk in chunks):
                    print(f"[告警] {item.id} 的 gold span 在 chunk_size={chunk_size} 下无法映射到 chunk：{span.doc}@{span.start}")
    return rows


def _print_digest(candidates: list[dict]) -> None:
    """在控制台打印候选句摘要（便于挑选 authoring）。"""
    current_doc = ""
    for candidate in candidates:
        if candidate["doc"] != current_doc:
            current_doc = candidate["doc"]
            print(f"\n=== {current_doc} ===")
        print(f"{candidate['id']} | {candidate['section']} | {candidate['start']}-{candidate['end']}")
        print(f"    {candidate['text']}")


def main(argv: list[str] | None = None) -> int:
    """命令入口。"""
    parser = argparse.ArgumentParser(description="构建 RAG 评测金标")
    parser.add_argument("--extract", action="store_true", help="只抽取候选句并写入 candidates.json")
    parser.add_argument("--print", action="store_true", help="打印候选句摘要")
    args = parser.parse_args(argv)

    if args.extract or args.print:
        candidates = extract_candidates()
        path = _write_candidates(candidates)
        print(f"候选句 {len(candidates)} 条，已写入 {path}")
        if args.print:
            _print_digest(candidates)
        return 0

    rows = build_gold()
    in_corpus = [row for row in rows if row["expect"] == "answer"]
    out_corpus = [row for row in rows if row["expect"] == "refuse"]
    type_counts: dict[str, int] = {}
    for row in in_corpus:
        type_counts[row["type"]] = type_counts.get(row["type"], 0) + 1
    print(f"已生成 {DATASET_PATH}")
    print(f"库内 {len(in_corpus)} 条，库外 {len(out_corpus)} 条，类型分布：{type_counts}")
    print(f"gold span 总数：{sum(len(row['gold_spans']) for row in rows)}")
    for query_type in IN_CORPUS_TYPES:
        if type_counts.get(query_type, 0) == 0:
            print(f"[告警] 缺少类型 {query_type}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
