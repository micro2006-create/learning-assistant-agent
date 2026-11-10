# 学习助手（Learning Assistant）

基于私有知识库的中文学习助手 Agent：**上传资料 → 提问（带引用）→ 出题 → 批改 → 解析**。
回答只依据知识库，检索不到就明确拒答，不编造。

## 技术栈

| 层 | 方案 |
|---|---|
| Agent | LangChain 1.x `create_agent` + LangGraph 中间件（工具监控 / 模型日志）、流式输出、多轮记忆 |
| 检索 | Chroma 向量库 + 中文切块 + MD5 去重 + 余弦相似度阈值拒答 |
| 对话模型 | DeepSeek 官方 `deepseek-flash`（OpenAI 兼容协议） |
| 嵌入模型 | 本地 `BAAI/bge-small-zh-v1.5`（fastembed，离线、免费、不需要任何 Key） |
| UI | Streamlit 单文件 |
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

## 目录结构

```
├── app.py                  # Streamlit 入口（聊天 / 上传 / 知识库 / 来源卡片）
├── agent/
│   ├── react_agent.py      # Agent 组装与流式问答
│   └── tools/
│       ├── agent_tools.py  # 5 个工具：检索 / 文档列表 / 出题 / 批改 / 解析
│       ├── middleware.py   # 工具监控 + 模型调用日志
│       └── quiz_service.py # 出题 / 判分 / 解析领域逻辑
├── rag/
│   ├── vector_store.py     # Chroma + 切块 + MD5 去重 + 检索
│   └── rag_service.py      # 检索 + 带 [S1] 编号的参考资料
├── model/factory.py        # 模型工厂（对话 / 嵌入）
├── utils/                  # 配置 / 文件 / 日志 / 路径 / 提示词
├── config/*.yml            # 参数配置
├── prompts/*.txt           # 提示词
├── data/                   # 知识文件 + 本地嵌入模型缓存（运行时）
├── chroma_db/              # 向量库（运行时）
├── .env                    # API Key（运行时，不提交）
├── requirements.txt
├── run.bat                 # 一键启动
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
- **调拒答严格度**：改 `config/chroma.yml` 的 `score_threshold`（越高越严格，默认 0.3）。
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

