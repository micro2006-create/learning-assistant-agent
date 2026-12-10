# 学习助手（Learning Assistant）

基于私有知识库的中文学习助手 Agent：**上传资料 → 提问（带引用）→ 出题 → 批改 → 解析**。
回答只依据知识库，检索不到就明确拒答，不编造。

## 技术栈

| 层 | 方案 |
|---|---|
| Agent | LangChain 1.x `create_agent` + LangGraph 中间件（工具监控 + 模型调用台账（耗时 / token））、流式输出、多轮记忆 |
| 检索 | Chroma 向量库 + 中文切块 + MD5 去重 + 余弦相似度阈值拒答 |
| 对话模型 | DeepSeek 官方 `deepseek-flash`（OpenAI 兼容协议） |
| 嵌入模型 | 本地 `BAAI/bge-small-zh-v1.5`（fastembed，离线、免费、不需要任何 Key） |
| UI | Streamlit 单文件 |
| API | FastAPI + Uvicorn（`/chat`、`/chat/stream` SSE、`/health`、`/kb/stats`，Pydantic 校验 + Swagger 文档） |
| 部署 | Dockerfile（python:3.11-slim，可挂载向量库与本地模型缓存复用） |
| 配置 | `config/*.yml` 放参数，`.env` 只放 API Key |

## 快速开始

### 环境要求

- Windows + Python 3.11 及以上（本机实测 3.13）
- 首次运行需要联网：安装依赖 + 下载本地嵌入模型（约 95MB，自动走 hf-mirror 镜像）
- 一个 DeepSeek API Key（https://platform.deepseek.com/api_keys）

### 启动

双击 **`run.bat`**：首次会自动创建虚拟环境、安装依赖，然后启动并自动打开浏览器；之后双击即秒开。

也可以命令行启动：

```bat
.venv\Scripts\python.exe -m streamlit run app.py
```

### 关闭

- 在启动窗口按 `Ctrl+C`，或**直接关闭那个控制台窗口**。
- 默认地址 http://localhost:8501；端口被占用时 Streamlit 会自动换到 8502，控制台会打印实际地址。

### 配置 Key

`.env`（已被 git 忽略）只需要一个 Key：

```dotenv
LLM_API_KEY=sk-你的-DeepSeek-API-Key
```

其余参数都在 `config/` 里，改配置不需要动代码。

## 使用流程

1. **上传资料**：左侧上传 PDF / TXT 后点「开始入库」；同一文件重复上传会按 MD5 自动跳过。
   也可以把文件直接放进 `data/` 目录，启动时自动入库。
2. **提问**：回答带 `[S1]` 引用编号，答案下方可展开「参考来源」查看原文与页码；知识库外的问题会明确拒答。
3. **出题**：说「帮我出 5 道关于深度学习的单选题」→ 返回试卷编号和题目（不含答案）。
4. **批改**：发「1-A 2-C 3-B」→ 自动判分 + 逐题错因。
5. **解析**：说「解析第 2 题」→ 给出解析和原文依据。

### 没有自己的资料？

`sample_docs/` 里附了 2 份示例笔记（RAG 基础、Agent 基础），拖进左侧上传框即可体验完整流程；示例数据不参与评测金标，仅用于演示。

## HTTP API 与 Docker

除 Streamlit 页面外，项目还提供一个 **FastAPI** 服务，把 RAG / Agent 能力暴露为 HTTP 接口（同一套检索、拒答、引用逻辑）。

### 本地启动

```bat
run_api.bat
REM 或
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

打开 <http://127.0.0.1:8000/docs> 查看 Swagger 文档并直接调试。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/kb/stats` | 知识库统计（文档数 / 片段数） |
| POST | `/chat` | 一次性返回：`{"question": "...", "session_id": "u1"}` |
| POST | `/chat/stream` | SSE 流式输出（`data: {"delta": "..."}`） |

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d "{\"question\":\"自注意力机制怎么计算？\",\"session_id\":\"demo\"}"
```

### Docker

```bash
docker build -t learning-assistant-api .
docker run --rm -p 8000:8000 --env-file .env learning-assistant-api
```

首次启动容器会在后台自动把 `data/` 里的资料入库（约 1~2 分钟）。如需保留索引、避免重复入库，挂载向量库、去重记录与本地模型缓存：

```bash
docker run --rm -p 8000:8000 --env-file .env -v "$PWD/chroma_db:/app/chroma_db" -v "$PWD/md5.txt:/app/md5.txt" -v "$PWD/data/models:/app/data/models" learning-assistant-api
```

> Windows PowerShell 注意：`-v` 用绝对路径，如 `-v "${PWD}\chroma_db:/app/chroma_db"`。

## 目录结构

```
├── app.py                  # Streamlit 入口（聊天 / 上传 / 知识库 / 来源卡片）
├── main.py                 # FastAPI 入口（/chat、/chat/stream、/health、/kb/stats）
├── agent/
│   ├── react_agent.py      # Agent 组装与流式问答
│   └── tools/
│       ├── agent_tools.py  # 5 个工具：检索 / 文档列表 / 出题 / 批改 / 解析
│       ├── middleware.py   # 工具监控 + 模型调用台账（耗时 / token）
│       └── quiz_service.py # 出题 / 判分 / 解析领域逻辑
├── rag/
│   ├── vector_store.py     # Chroma + 切块 + MD5 去重 + 检索
│   └── rag_service.py      # 检索 + 带 [S1] 编号的参考资料
├── model/factory.py        # 模型工厂（对话 / 嵌入）
├── evaluation/             # 评测中台：语料金标 / 检索消融 / 答案级指标 / 报告
├── utils/                  # 配置 / 文件 / 日志 / 路径 / 提示词
├── config/*.yml            # 参数配置
├── prompts/*.txt           # 提示词
├── data/                   # 知识文件 + 本地嵌入模型缓存（运行时）
├── chroma_db/              # 向量库（运行时）
├── .env                    # API Key（运行时，不提交）
├── requirements.txt
├── run.bat                 # 一键启动（Streamlit）
├── run_api.bat             # 一键启动（HTTP API）
├── Dockerfile              # 镜像构建（python:3.11-slim）
├── .dockerignore
└── README.md
```

## 配置说明

| 文件 | 作用 |
|---|---|
| `config/rag.yml` | 对话 / 嵌入模型、本地模型缓存目录与下载镜像 |
| `config/chroma.yml` | 向量库、知识文件目录、切块、检索条数、拒答阈值 |
| `config/agent.yml` | 单轮最大执行步数 |
| `config/prompts.yml` | 提示词文件路径 |
| `.env` | 只放 API Key |

常用调整：

- **换对话模型**：改 `config/rag.yml` 的 `chat_provider` / `chat_model_name`（预设见 `model/factory.py`）。
- **换嵌入模型**：改 `embedding_model_name` 后，删除 `chroma_db/` 和 `md5.txt` 重新入库（不同模型的向量空间不通用）。
- **调拒答严格度**：改 `config/chroma.yml` 的 `score_threshold`（越高越严格，当前 0.50，由评测标定）。
- **改提示词**：直接编辑 `prompts/*.txt`，重启生效。

## 常见问题

1. **首次启动很慢**：第一次会下载约 95MB 的本地嵌入模型（自动走 hf-mirror 镜像），之后完全离线可用。
2. **上传 PDF 提示没有可提取文本**：扫描版 PDF 没有文字层，暂不支持 OCR。
3. **回答总是拒答**：知识库为空、阈值过高，或问题与资料措辞差异过大，可调低 `score_threshold`。
4. **端口被占用**：控制台会显示实际地址（如 8502），打开那个地址即可。
5. **日志**：`logs/*.log`（按天），包含完整工具调用与模型调用记录，排查问题先看这里。

## 维护约定

- 业务代码只通过 `model/factory.py` 获取模型，禁止直接 import 模型类；
- 可调参数放 `config/*.yml` 或 `.env`，不硬编码到业务代码；
- `data/`、`chroma_db/`、`md5.txt`、`logs/` 是运行时数据，已在 `.gitignore` 中。

## 评测中台（evaluation/）

> 一句话：用**自建金标**对「切块 → 向量检索 → 阈值拒答 → Agent 作答」做可复现的离线评测，
> 通过 11 组参数消融定位最优配置并已回写生产、重建索引；报告同时披露引用与拒答的真实短板。

### 目录结构

```
evaluation/
├── run_eval.py            # CLI 入口：--stage retrieval / answer / all
├── config.py              # 基线(800/150,k=4,th=0.30)、消融矩阵、阈值扫描、评测口径
├── corpus.py              # 语料解析 + 按参数切块（复用线上 splitter，带字符区间）
├── dataset.py             # 金标 JSONL 读取、校验、类型统计
├── index.py               # 独立内存向量索引（numpy 余弦，不写生产 chroma_db）
├── metrics.py             # Recall@k / Precision@k / Hit@k / MRR / nDCG@k / MAP + 拒答指标
├── retrieval_eval.py      # 11 组消融 + 阈值标定 + badcase
├── hybrid.py              # 可选：字符 bigram BM25 + 向量 RRF 混合检索对照
├── answer_eval.py         # 真实 ReactAgent 抽样作答：引用支撑 / 拒答 / 首 token 延迟
├── report.py              # summary.json / ablation.json / report.md / report.html
├── tools/                 # 语料生成与校验、金标构建、生产回写与重建、生产冒烟
├── dataset/               # gold_queries.jsonl 自建金标 + README 标注规范（_build/ 为标注中间产物）
└── results/               # summary.json、ablation.json、report.md/html、answer_details.json 等
```

### 快速开始（3 分钟跑通）

前置：已完成 `.venv` 依赖安装，并把语料放进 `data/`（可用 `sample_docs/` 里的示例笔记，或上传自己的资料）。

```bash
# 1）检索 + 消融（离线，约 10~60s，不调用大模型、不改生产库）
.venv\Scripts\python.exe -m evaluation.run_eval --stage retrieval
# 2）答案级（调用真实 ReactAgent，约 2.5 分钟）
.venv\Scripts\python.exe -m evaluation.run_eval --stage answer
# 3）全量（= 1 + 2，一次生成全部产物）
.venv\Scripts\python.exe -m evaluation.run_eval --stage all
```

产物：`evaluation/results/summary.json`（扁平指标，供简历/看板读取）、`ablation.json`（11 组配置 + Top-10 badcase）、
`report.md` / `report.html`（自包含报告，含指标卡片、对比图、消融表、badcase）、
`answer_details.json`（答案级逐条明细）。金标标注规范见 `evaluation/dataset/README.md`。

只做维护时才需要：
```bash
.venv\Scripts\python.exe -m evaluation.tools.check_corpus          # 语料长度/章节/重复校验
.venv\Scripts\python.exe -m evaluation.tools.build_gold --extract  # 重抽金标候选句
.venv\Scripts\python.exe -m evaluation.tools.build_gold            # 生成并校验 gold_queries.jsonl
.venv\Scripts\python.exe -m evaluation.tools.apply_production_config  # 把最优配置落地并重建生产索引（会改 config 与 chroma_db）
.venv\Scripts\python.exe -m evaluation.tools.smoke_production      # 生产冒烟：库内能答 + 库外拒答
```

### 评测口径（一句话版）

- **相关性**：金标标注在源文件**字符区间**上；chunk 支撑 span 当且仅当
  `overlap >= max(40, min(0.5*span_len, 0.5*chunk_len, 300))`，切块参数变化时自动重新映射；
- **Recall@k**：top-k 覆盖的 gold span 占比（多跳按 span 平均）；**Hit@k**：是否至少覆盖一个 span；
  **Precision@k**：top-k 中相关 chunk 占比；**MRR / nDCG@k / MAP**：二值相关性的排序质量；
- **拒答**：库外问题检索为空的比例（拒答准确率）；库内问题检索为空的比例（误拒率）；
- **答案级**：引用出现率、引用支撑正确率（[Sn] 对应来源 chunk 与 gold span 重叠）、库外拒答率、首 token / 总响应 P50/P90；
- 所有消融配置统一在 **k=4 的评测口径**下比较，保证跨配置可比。

### 语料与金标规模

- 语料：6 份文档、74,189 字符；最终生产切块（300/56）下 **361 个 chunk**（旧 800/150 口径 117 个）。
  新增 4 份中文学习笔记（统计学习 / 神经网络与深度学习 / 大模型与 Transformer / RAG 与 Agent 实践），
  每份约 1.8 万字、20 章，已通过章节结构、长度与跨文档重复片段校验；
- 金标：**78 条 query**（库内 62 + 库外 16），**72 个 gold span**；
  类型分布：单点事实 20 / 口语化改写 12 / 同义术语 10 / 跨文档多跳 10 / 章节总结 10 / 库外拒答 16。

### 当前指标（基线 vs 最优，均为真实运行结果）

| 指标 | 基线 800/150, k=4, th=0.30 | 最优 300/56, k=4, th=0.50 | 变化 |
|---|---|---|---|
| Recall@4 | 0.6452 | **0.8065** | **+16.13pp** |
| Hit@4 | 0.6935 | **0.8387** | +14.52pp |
| Precision@4 | 0.1774 | 0.2258 | +4.84pp |
| MRR | 0.5470 | 0.6989 | +0.1519 |
| nDCG@4 | 0.5408 | 0.6882 | +14.75pp |
| MAP@4 | 0.4940 | 0.6405 | +14.65pp |
| 库外拒答准确率 | 0.1875 | **0.9375** | **+75.00pp** |
| 库内误拒率 | 0.0 | 0.0 | 0 |

- 消融：11 组配置（chunk_size ∈ {300,500,800} × k ∈ {3,4,5} × threshold ∈ {0.30,0.40,0.50}，含组合验证），检索阶段约 11s；
- 最优配置已回写 `config/chroma.yml`（chunk_size=300、chunk_overlap=56、k=4、score_threshold=0.50），
  并按新配置重建了生产索引（361 chunks）。如需回到旧的 800/150 口径：改回配置 → 删除 `chroma_db/` 与 `md5.txt` →
  启动应用自动重新入库即可（切块参数与向量库必须配套重建）。

### 关键结论

1. **切块粒度是最有效杠杆**：800→300 后 Recall@4 从 64.5% 提升到 80.6%（+16.13pp）。
   长笔记在 800 字切块下会把多个主题混进一个向量，细粒度切块让「问题 ↔ 片段」的语义更聚焦；
2. **阈值 0.30 在语料扩容后几乎失效**：语料变多后库外问题几乎总能撞到相似片段，基线拒答准确率只有 18.75%。
   在「误拒率 ≤5%」约束下扫描阈值，0.50 时库外拒答 93.75%、误拒率仍为 0，且库内 Recall@4 不变——
   这是最容易上线的一项调参（已随重建回写）。

### 答案级评测（真实 ReactAgent，抽样 30 条：20 库内 + 10 库外）

| 指标 | 数值 |
|---|---|
| 引用出现率 | 100.0% |
| 引用支撑正确率 | 27.7%（23/83 条引用与 gold span 重叠） |
| 库外拒答率 | 100.0%（10/10） |
| 库内误拒率 | 10.0%（2/20） |
| 首 token 延迟 P50 / P90 | 1656ms / 3196ms |
| 总响应延迟 P50 / P90 | 4533ms / 7649ms |
| error 数 | 0 |

可选对照：BM25（字符 bigram）+ 向量 RRF 混合检索 Recall@4 为 79.03%（纯向量 80.65%，**-1.61pp**），
nDCG@4 +2.62pp，检索耗时 P50 0.38ms（纯向量 0.06ms）——排序质量略升但召回下降、且引入字面匹配噪声，
**最终未采用**，线上仍用纯向量检索。

### 生产冒烟（`evaluation/results/production_smoke.json`）

- 库内问题「自注意力机制的完整计算公式是什么？」：检索命中 8 条（Agent 自主检索 2 次）、答案含 14 个引用，正常作答；
- 库外问题「红烧肉怎么做才能肥而不腻？」：明确拒答，未编造引用；
- 生产配置与片段数：chunk 300/56、k=4、阈值 0.50、361 chunks。

### 局限与后续改进

1. **引用支撑正确率偏低（27.7%）但口径严格**：要求被引用 chunk 必须与 gold span 有字符重叠。
   83 条引用中 23 条支撑；未支撑的 60 条里 21 条来自同章节、28 条来自同文档其他章节、11 条来自其他文档
   （按文档维度 86.7% 的引用仍指向 gold 所在文档）。原因是模型平均每条答案引用约 4 条来源，
   会把同文档相关正确内容一并标注，而金标只标回答该问题的最小事实区间——**引用粒度偏粗**是真实待改进点，
   后续应做 citation-aware 提示词（每条结论只标注最直接来源）与逐句引用评测；
2. **金标为单人标注**：62 条库内 + 16 条库外由同一人标注与复核，缺 Cohen's κ 一致性校验；
   后续双人独立标注抽检（目标 κ ≥ 0.8）并复盘分歧 span；
3. **库外样本量小**：仅 16 条，拒答准确率 93.75%（15/16）的 95% Wilson 置信区间约 [72%, 99%]，
   不能当作线上真实拒答率；后续应扩充到 ≥100 条库外问题（口语化、时事、跨领域、多轮追问）；
4. **答案级样本与延迟波动**：答案级仅 30 条，首 token / 总响应受 API 网络波动影响（多次运行 P50 约 1.1~1.7s）；
   后续固定时段重复 3 次取中位数，并把 P95、错误率纳入发布门禁。

## 部署到 Streamlit Community Cloud（可选）

1. 用 GitHub 账号登录 <https://share.streamlit.io>，选择 **New app**；
2. Repository 选本仓库，Main file path 填 `app.py`；
3. 在 **Advanced settings → Secrets** 里填：

   ```toml
   LLM_API_KEY = "sk-你的-DeepSeek-API-Key"
   ```

4. 部署完成后上传 `sample_docs/` 里的示例笔记即可体验（云端不读 `.env`，代码会优先读环境变量、其次读 `st.secrets`）。

> 说明：Streamlit Cloud 免费实例磁盘非持久化，重启后已上传的资料需要重新上传；生产使用建议把向量库外置。



