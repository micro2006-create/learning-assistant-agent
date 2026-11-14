# 自建金标测试集（gold_queries.jsonl）

本目录是 RAG 评测中台的**自建金标**：78 条 query，其中库内 62 条、库外 16 条，共 72 个
gold span。所有标注均来自语料原文，可回查、可复现。

## 1. 为什么自建金标

公开中文检索数据集（如 C-MTEB 子集）与「私有知识库学习助手」的语料分布不一致：
本项目的语料是自建的中文学习笔记，query 多为学习者自然提问（口语化、术语混用、跨章节多跳）。
因此评测集按「语料 → 候选句 → 人工改写 query → 回标字符区间」的流程自建，
保证每条 query 的 gold span 确实回答了该问题，而不是为了刷分把无关段落标成 gold。

## 2. 语料与命名规范

评测语料为 `dsh1/data/` 下的 6 份文档（新增 4 份 + 原有 2 份）：

| 文件 | 类型 | 说明 |
|---|---|---|
| `统计学习方法笔记.txt` | 自建 | 统计学习三要素、损失与风险、感知机/SVM/EM/HMM/CRF 等，20 章 |
| `神经网络与深度学习笔记.txt` | 自建 | 激活函数、反向传播、优化器、CNN/RNN/VAE/GAN 等，20 章 |
| `大模型与Transformer笔记.txt` | 自建 | 自注意力、位置编码、Scaling Law、LoRA、量化、评测等，20 章 |
| `RAG与Agent应用实践.txt` | 自建 | 切块、嵌入、向量库、阈值、混合检索、评测、ReAct、LangGraph 等，20 章 |
| `机器学习基础笔记.txt` | 原有 | 监督学习/梯度下降/学习率/过拟合，短篇 |
| `深度学习补充讲义.pdf` | 原有 | 2 页文字层 PDF（字符编码不可靠，见第 8 节） |

命名规范：`<主题>笔记.txt` / `<主题>与<主题>.txt`，中文文件名、无空格、无版本号；
正文用 `【第X章 ...】` 作为章节标题，段落之间空行，便于按标题理解与按标点切块。
新增 4 份语料每份约 1.8 万字符（约 54KB UTF-8），共 74,189 字符；
在最优切块（chunk_size=300 / overlap=56）下全库 **361 个 chunk**（旧 800/150 口径为 117 个）。
> 注：任务初始建议「每份 4–8KB」，但中文 UTF-8 下 4–8KB 仅约 1300–2700 字，
> 在 chunk_size=800 口径下每份只够 2–4 个 chunk，无法达到「全库 ≥100 chunk」的验收目标，
> 因此按 chunk 目标反推，每份扩充到约 1.8 万字（并通过去重与具体性校验，无凑字数段落）。

语料质量校验（章节数、长度、跨文档重复 60 字片段、数字/公式具体性）：
```bash
cd dsh1
.venv\Scripts\python.exe -m evaluation.tools.check_corpus
```

## 3. 标注坐标定义

- `gold_spans[].doc`：`data/` 下的文件名（如 `统计学习方法笔记.txt`）；
- `start` / `end`：**源文件全文的 Python 字符串下标区间 `[start, end)`**（含 start、不含 end，
  对 `.txt` 直接按字符统计；与切块结果完全解耦）；
- `note`：该区间原文回答了 query 的哪一点（人工写，便于复核）；
- 跨文档多跳：`gold_spans` 多条，分别来自不同文档；
- PDF：若无法稳定标注字符区间，可用 `{"doc": "...pdf", "page": 3}` 按页匹配；
  本项目 PDF 文字层不可靠（见第 8 节），因此未给 PDF 标注 gold span。

## 4. 五类库内 query + 库外拒答

| type | 中文名 | 条数 | 标注规则 |
|---|---|---|---|
| `fact` | 单点事实 | 20 | 原文有明确、唯一的事实句（公式/数值/定义/流程）；span 覆盖该事实句 |
| `colloquial` | 口语化改写 | 12 | 用学习者口语提问，gold span 与原文表述不同但语义对应 |
| `synonym` | 同义术语 | 10 | query 使用同义术语/缩写（如「TTFT」「权重衰减」「RMSNorm」），原文可能用另一种叫法 |
| `multihop` | 跨文档多跳 | 10 | 问题需要 ≥2 份文档的信息；`gold_spans` 至少 2 条，分别指向不同文档 |
| `summary` | 章节总结 | 10 | 要求概括某一章；gold span 由该章节 2~3 个关键句合并成一个连续区间 |
| `refuse` | 库外问题 | 16 | `expect="refuse"`、`gold_spans=[]`；覆盖常识、时事、其他领域，确认语料中无对应内容 |

其余字段：`id`（q001…q078，唯一）、`query`（问题文本）、`expect`（`answer` / `refuse`）。

## 5. 生成方式（半自动、可复核）

1. `evaluation/tools/build_gold.py` 从 4 份 txt 语料中按章节抽取候选句
   （每章取具体性最高的 2 句：含公式/数字/定义/流程/常见坑的句子优先），
   候选句自带编号与真实字符区间；
2. 人工阅读候选句后，在 `_build/gold_spec.jsonl` 中编写 query，并用候选编号 `refs` 引用
   **真正回答该 query 的原文**（多组 refs 展开为多个 gold span；同一组多个候选合并为一个连续区间）；
3. 运行 build 工具把候选编号**确定性展开**为字符区间，生成 `gold_queries.jsonl`，
   并自动校验：id 唯一、类型合法、expect 与 gold_spans 自洽、区间落在真实文档长度内、
   区间长度 ≥30 字符、在 300/500/800 三档切块下都能映射到至少一个 chunk。

```bash
cd dsh1
.venv\Scripts\python.exe -m evaluation.tools.build_gold --extract   # 重新抽取候选（写入 _build/candidates.json）
.venv\Scripts\python.exe -m evaluation.tools.build_gold             # 由 _build/gold_spec.jsonl 生成并校验
```
`_build/` 下保留人工标注规格 `gold_spec.jsonl` 与候选池 `candidates.json`，用于审计「query ↔ 原文」的对应关系。

## 6. 金标统计（当前版本）

- 总 query：78（库内 62 / 库外 16）
- gold span：72（平均长度 140.3 字符，最短 50，最长 710）
- 类型分布：fact 20 / colloquial 12 / synonym 10 / multihop 10 / summary 10 / refuse 16
- 多跳：10 条 query，每条恰好覆盖 2 份文档
- span 文档分布：RAG 与 Agent 应用实践 30、大模型与 Transformer 18、
  神经网络与深度学习 12、统计学习方法 12

## 7. 与指标口径的映射（切块无关）

查询与 chunk 的相关性不依赖固定切块：一个 chunk 支撑某个 gold span，当且仅当
`overlap >= max(40, min(0.5*span_len, 0.5*chunk_len, 300))` 字符
（`overlap` 为字符区间交集长度）。因此切换 chunk_size / overlap 时，金标自动重新映射到新 chunk，
消融实验的对比口径保持一致。指标定义见 `evaluation/report.py` 与 `dsh1/README.md` 的评测章节。

## 8. 已知局限

- **PDF 不参与金标**：`深度学习补充讲义.pdf` 的文字层无法稳定解码为 Unicode
  （pypdf 提取出 U+FFFD 替换字符），无法可靠标注字符区间，故仅作为检索噪声保留在语料中；
- **单标注者**：标注与复核由同一评测工程师完成，未做双人一致性检验；
- **库外样本量**：16 条库外问题覆盖常识/时事/其他领域，但无法穷尽真实线上分布，
  拒答指标应理解为该样本集上的估计；
- **标注粒度**：部分 gold span 为「关键句合并区间」，区间内可能包含少量过渡句，判定时按重叠比例容忍
  （公式见第 7 节），这是为了在切换切块尺寸时保持稳定。
