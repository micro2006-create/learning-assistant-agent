# 学习助手（Learning Assistant）

基于 **LangChain + Chroma + ReAct Agent** 的个人学习助手 MVP：上传 PDF / TXT 构建私有知识库，
通过 RAG 检索作答（带引用、无依据会拒答），并支持**出题、批改、解析**。

- LLM / 嵌入模型：千问AI平台（qwen3.8-flash + qwen3.7-text-embedding，OpenAI 兼容协议；也支持百炼 / DeepSeek / OpenAI）
- UI：Streamlit
- 去重：文件 MD5 单文件注册表（`data/md5_registry.json`）
- 日志：控制台精简 + 文件全量（按天轮转，默认保留 365 天）

---

## 一、快速开始

### 1. 环境准备

```bash
# 需要 Python 3.11+（Streamlit 1.67 的要求）
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
# 需要完全复现时（含全部传递依赖的精确版本）：
# pip install -r requirements.lock.txt
```

### 2. 配置密钥

```bash
# 复制模板
copy .env.example .env        # Windows
cp .env.example .env          # macOS / Linux
```

编辑 `.env`，填入阿里云百炼 API Key：

```dotenv
LLM_API_KEY=sk-你的百炼Key
EMBEDDING_API_KEY=          # 留空自动复用 LLM_API_KEY
```

### 3. 启动自检（可选但推荐）

```bash
python scripts/healthcheck.py
# 端到端冒烟：真实调用 API，验证 入库/去重/检索/引用/拒答/出题/批改/解析
python scripts/smoke_e2e.py
```

> `smoke_e2e.py` 使用独立的 `.smoke/` 数据目录，不会污染正式知识库；会消耗约 6~8 次模型调用额度。

### 4. 启动应用

```bash
streamlit run app/streamlit_app.py
# 或
run.ps1            # Windows
./run.sh           # macOS / Linux
```

> Windows 若提示「禁止运行脚本」，可改用：
> `powershell -ExecutionPolicy Bypass -File .\run.ps1`

浏览器打开 http://localhost:8501 即可使用。

---

## 二、使用流程

1. **上传资料**：左侧上传 PDF / TXT（单文件 ≤ 30MB）。同一文件重复上传会被 MD5 识别并跳过；
2. **提问**：输入问题，回答只基于知识库，带 `[S1]` 引用，可展开查看原文与页码；
3. **出题**：例如「帮我出 5 道关于梯度下降的单选题」；
4. **作答与批改**：按「1-A 2-正确 3-填空答案」格式发送答案，自动判分；
5. **解析**：例如「解析第 1、3 题」，解析会标注原文依据。

知识库外的问题会明确拒答，而不是编造答案。

---

## 三、目录结构

```
├── app/                      # Streamlit UI
│   ├── streamlit_app.py      # 应用入口：页面、对话、上传、会话状态
│   └── ui_components.py      # 上传区 / 知识库表格 / 来源卡片等组件
├── core/                     # 业务核心
│   ├── config.py             # 全局配置（.env → Settings）
│   ├── factory.py            # 模型工厂：切换 LLM / 嵌入模型的唯一入口
│   ├── models.py             # pydantic 数据模型
│   ├── prompts.py            # 全部提示词（版本化）
│   ├── file_io.py            # 文件读取 / 编码识别 / PDF 解析
│   ├── dedup.py              # MD5 计算 + 单文件注册表
│   ├── chunking.py           # 中文切块
│   ├── ingest.py             # 入库编排（去重 → 切块 → 向量化 → 登记）
│   ├── vectorstore.py        # Chroma 封装
│   ├── retrieval.py          # 召回 + 阈值 + MMR + 查询改写
│   ├── citations.py          # 引用解析与合法性校验
│   ├── agent.py              # ReAct Agent 组装与问答编排
│   ├── tools.py              # 5 个工具：检索 / 文档列表 / 出题 / 批改 / 解析
│   └── quiz.py               # 试卷仓库、判分、解析
├── utils/
│   ├── logger.py             # 控制台 + 文件双通道日志
│   ├── text.py               # 文本归一化
│   └── exceptions.py         # 业务异常与用户友好文案
├── scripts/
│   ├── healthcheck.py        # 启动自检
│   ├── smoke_e2e.py          # 端到端冒烟（真实 API，隔离数据目录）
│   └── reindex.py            # 换嵌入模型后重建向量库
├── tests/                    # pytest 测试
├── data/                     # 运行时数据（git 忽略）
│   ├── uploads/              # 原始文件（按 MD5 命名）
│   ├── chroma/               # 向量库
│   └── md5_registry.json     # 去重登记文件
├── logs/                     # app.log / error.log（git 忽略）
├── .streamlit/config.toml    # Streamlit 服务配置
├── .env.example              # 配置模板
├── requirements.txt          # 直接依赖（精确版本）
├── requirements.lock.txt     # 全量依赖锁文件（122 个包）
└── run.ps1 / run.sh          # 一键启动
```

---

## 四、日常维护

| 场景 | 操作 |
|---|---|
| 换 LLM（如 qwen-max） | 改 `.env` 的 `LLM_MODEL`，重启 |
| 换厂商 | 改 `.env` 的 `LLM_PROVIDER` + `LLM_BASE_URL` + `LLM_MODEL`，或改 `core/factory.py` 预设表 |
| 换嵌入模型 | 改 `.env`，然后运行 `python scripts/reindex.py` 重建向量库 |
| 调检索效果 | 改 `.env` 的 `SCORE_THRESHOLD` / `TOP_K` / `CHUNK_SIZE`，调切块参数后需 reindex |
| 改提示词 | 编辑 `core/prompts.py`，同步递增 `PROMPT_VERSION` |
| 加新工具 | 在 `core/tools.py` 用 `@tool` 定义并加入 `TOOLS` 列表 |
| 升级依赖 | 修改 `requirements.txt` 后重新生成锁文件并跑通 `pytest` |
| 查看日志 | `logs/app.log`（全量）、`logs/error.log`（仅错误），按天轮转 |

**重要约定**：

- 业务层禁止直接 import 模型类，统一走 `factory.py`；
- 所有可调参数进 `config.py` / `.env`，禁止硬编码；
- 入库失败会回滚向量并撤销 MD5 登记，用户可直接重试；
- `data/` 与 `logs/` 已在 `.gitignore` 中，不会误提交。

---

## 五、测试

```bash
pytest -q
```

测试默认不访问网络：去重、切块、引用校验、判分等纯逻辑全部可离线运行；
调用真实模型的端到端验证请先配置 `.env` 后手动执行 `scripts/healthcheck.py`。

测试覆盖：MD5 去重与注册表原子写、入库重复/类型/空文本分支、检索阈值与 MMR、
引用合法性校验、拒答链路、出题判分与答案解析（约 20 个用例）。

### 端到端冒烟（真实 API）

```bash
python scripts/smoke_e2e.py
```

在隔离目录中依次验证：TXT/PDF 入库 → MD5 去重 → 检索 → 带引用问答 → 库外拒答 →
出题 → 判分 → 解析。当前版本已用真实百炼 API 跑通全部 13 项检查。

---

## 六、常见问题

**Q1：提示「缺少 LLM_API_KEY」？**
未创建 `.env` 或 Key 为空。复制 `.env.example` 为 `.env` 并填写百炼 Key。

**Q2：上传 PDF 提示「没有可提取的文本」？**
该 PDF 是扫描件（图片），MVP 不支持 OCR，请上传文字版 PDF 或先用工具转文字。

**Q3：回答总是拒答？**
可能知识库为空、相似度阈值过高（调低 `SCORE_THRESHOLD`），或问题措辞与原文差异大（可开启 `USE_QUERY_REWRITE=true`）。

**Q4：换了嵌入模型后检索变乱？**
必须运行 `python scripts/reindex.py` 重建向量库，否则新旧向量维度/语义空间不一致。

**Q5：如何彻底重置？**
停止应用后删除 `data/chroma/`、`data/md5_registry.json`、`data/uploads/*` 即可。

---

## 七、免责与边界

- 回答质量取决于上传资料质量与检索命中，工程上保证「可溯源 + 无依据拒答」，但不能保证 100% 无幻觉；
- 仅支持文本型 PDF 与 UTF-8/GBK 编码 TXT；
- MVP 为单用户场景，未做多租户隔离与权限控制。
