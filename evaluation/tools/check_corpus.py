"""语料质量校验：长度、章节结构、重复段落与具体性（评测中台使用，非线上依赖）。

用法（在 dsh1 根目录）：
    .venv\\Scripts\\python.exe -m evaluation.tools.check_corpus
"""

from __future__ import annotations

import os
import re
import sys
from collections import Counter

from utils.file_handler import get_file_documents
from utils.path_tool import get_abs_path

# 允许进入评测语料的文件后缀（与 config/chroma.yml 的 allow_knowledge_file_type 一致）
ALLOWED_SUFFIX = (".txt", ".pdf")
# 每份语料建议的最低字符数：chunk_size=800/overlap=150 时约 650 字/块，
# 为满足「全库 ≥100 chunk」目标，4 份新语料每份需约 1.6 万字符（约 48KB）。
MIN_CHARS = 15000
MAX_SHINGLE_HIT = 3  # 同一 60 字片段在全库最多出现次数（超过视为重复凑字数）


def _shingles(text: str, width: int = 60) -> list[str]:
    """抽取 width 字滑动窗口，用于跨文档重复检测。"""
    clean = re.sub(r"\s+", "", text)
    if len(clean) <= width:
        return [clean]
    return [clean[i : i + width] for i in range(0, len(clean) - width + 1, 10)]


def main() -> int:
    """打印语料统计与告警，返回 0 表示通过。"""
    warnings: list[str] = []
    rows: list[tuple[str, int, int]] = []
    all_shingles: Counter[str] = Counter()

    for name in sorted(os.listdir(get_abs_path("data"))):
        path = get_abs_path(os.path.join("data", name))
        if not os.path.isfile(path) or not name.lower().endswith(ALLOWED_SUFFIX):
            continue
        text = "\n".join(doc.page_content for doc in get_file_documents(path))
        chars = len(text)
        sections = len(re.findall(r"【[^】]{2,40}】", text))
        rows.append((name, chars, sections))
        all_shingles.update(set(_shingles(text)))

    dup = {key: count for key, count in all_shingles.items() if count > MAX_SHINGLE_HIT}
    print("文件                         字符数   章节数   说明")
    for name, chars, sections in rows:
        note = ""
        if name.startswith(("统计学习方法笔记", "神经网络与深度学习笔记", "大模型与Transformer笔记", "RAG与Agent应用实践")):
            if chars < MIN_CHARS:
                warnings.append(f"{name} 只有 {chars} 字符，低于建议的 {MIN_CHARS}")
            if sections < 18:
                warnings.append(f"{name} 只有 {sections} 个【章节】标题，结构不完整")
            if not re.search(r"[0-9]", text):
                warnings.append(f"{name} 不含数字，缺少具体数值")
        print(f"{name:<28} {chars:>7} {sections:>8}   {note}")

    print(f"\n跨文档重复片段（60 字窗口，出现 >{MAX_SHINGLE_HIT} 次）：{len(dup)} 个")
    for text, count in list(dup.items())[:10]:
        warnings.append(f"重复片段出现 {count} 次：{text[:40]}…")

    print("\n校验结果：")
    if warnings:
        for item in warnings:
            print("  [告警] " + item)
        return 1
    print("  通过：语料规模、章节结构与去重均达标")
    return 0


if __name__ == "__main__":
    sys.exit(main())
