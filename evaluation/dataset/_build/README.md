# 金标构建中间产物（可审计、可重生成）

本目录不属于运行时交付物，保留它是为了让「query ↔ 原文 gold span」的对应关系可被复核：

| 文件 | 说明 |
|---|---|
| `gold_spec.jsonl` | 人工标注规格：每条 query 用候选句编号 `refs` 引用真正回答问题的原文（一组 refs = 一个 gold span） |
| `candidates.json` | `build_gold.py --extract` 从语料抽取的候选句池（编号、章节、字符区间、原文） |

生成流程：

```bash
cd dsh1
# 1）重新抽取候选句（覆盖 candidates.json）
.venv\Scripts\python.exe -m evaluation.tools.build_gold --extract
# 2）由 gold_spec.jsonl 确定性展开为 ../gold_queries.jsonl，并校验区间/类型/切块可映射性
.venv\Scripts\python.exe -m evaluation.tools.build_gold
```

`gold_queries.jsonl` 中的 `start/end` 均由候选句的真实字符区间自动展开，不是手工抄写数字，
因此改语料后重跑上述两步即可校验标注是否仍然成立。标注规范详见 `../README.md`。
