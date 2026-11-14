"""评测中台配置：路径、生产基线、消融矩阵、评测集与结果目录。

约定：
- 所有路径都相对 dsh1 工程根目录解析，不写死绝对路径；
- 生产基线固定为「初始线上配置」800/150/k=4/th=0.3，不随 config/chroma.yml 回写而变化，
  保证多次评测可复现、基线不漂移；
- 切块分隔符与线上 config/chroma.yml 保持一致，避免评测口径与生产不一致。
"""

from __future__ import annotations

from utils.config_handler import chroma_conf
from utils.path_tool import get_abs_path

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
PROJECT_ROOT: str = get_abs_path("")
DATA_DIR: str = get_abs_path("data")
EVAL_DIR: str = get_abs_path("evaluation")
DATASET_PATH: str = get_abs_path("evaluation/dataset/gold_queries.jsonl")
DATASET_README_PATH: str = get_abs_path("evaluation/dataset/README.md")
RESULTS_DIR: str = get_abs_path("evaluation/results")
SUMMARY_PATH: str = get_abs_path("evaluation/results/summary.json")
ABLATION_PATH: str = get_abs_path("evaluation/results/ablation.json")
ANSWER_DETAILS_PATH: str = get_abs_path("evaluation/results/answer_details.json")
REPORT_MD_PATH: str = get_abs_path("evaluation/results/report.md")
REPORT_HTML_PATH: str = get_abs_path("evaluation/results/report.html")
# 生产重建记录（由 tools/apply_production_config.py 写入，run_eval 汇总时引用）
PRODUCTION_REBUILD_PATH: str = get_abs_path("evaluation/results/production_rebuild.json")

# 允许纳入评测语料的文件类型（与 config/chroma.yml 的 allow_knowledge_file_type 一致）
ALLOWED_SUFFIX: tuple[str, ...] = tuple(f".{item.lstrip('.').lower()}" for item in chroma_conf["allow_knowledge_file_type"])

# 切块分隔符：直接复用线上配置
SEPARATORS: list[str] = list(chroma_conf["separators"])

# ---------------------------------------------------------------------------
# 生产基线（固定为初始线上配置：chunk_size=800, chunk_overlap=150, k=4, threshold=0.3）
# ---------------------------------------------------------------------------
BASELINE: dict = {
    "label": "baseline(800/150,k=4,th=0.30)",
    "chunk_size": 800,
    "chunk_overlap": 150,
    "k": 4,
    "threshold": 0.30,
}

# 消融实验矩阵：单因素变化 + 组合验证，共 11 组（含基线）
# 说明：chunk_size 变化时保持 overlap/chunk_size=150/800≈0.1875 的相同重叠比例，
#       避免「小切块重叠比例过高」带来的口径差异。
ABLATION_CONFIGS: list[dict] = [
    dict(BASELINE),
    {
        "label": "chunk300(300/56,k=4,th=0.30)",
        "chunk_size": 300,
        "chunk_overlap": 56,
        "k": 4,
        "threshold": 0.30,
    },
    {
        "label": "chunk500(500/94,k=4,th=0.30)",
        "chunk_size": 500,
        "chunk_overlap": 94,
        "k": 4,
        "threshold": 0.30,
    },
    {
        "label": "k3(800/150,k=3,th=0.30)",
        "chunk_size": 800,
        "chunk_overlap": 150,
        "k": 3,
        "threshold": 0.30,
    },
    {
        "label": "k5(800/150,k=5,th=0.30)",
        "chunk_size": 800,
        "chunk_overlap": 150,
        "k": 5,
        "threshold": 0.30,
    },
    {
        "label": "th0.40(800/150,k=4,th=0.40)",
        "chunk_size": 800,
        "chunk_overlap": 150,
        "k": 4,
        "threshold": 0.40,
    },
    {
        "label": "th0.50(800/150,k=4,th=0.50)",
        "chunk_size": 800,
        "chunk_overlap": 150,
        "k": 4,
        "threshold": 0.50,
    },
    {
        "label": "th0.55(800/150,k=4,th=0.55)",
        "chunk_size": 800,
        "chunk_overlap": 150,
        "k": 4,
        "threshold": 0.55,
    },
    {
        "label": "combo300th0.40(300/56,k=4,th=0.40)",
        "chunk_size": 300,
        "chunk_overlap": 56,
        "k": 4,
        "threshold": 0.40,
    },
    {
        "label": "combo300th0.50(300/56,k=4,th=0.50)",
        "chunk_size": 300,
        "chunk_overlap": 56,
        "k": 4,
        "threshold": 0.50,
    },
    {
        "label": "combo500th0.55(500/94,k=4,th=0.55)",
        "chunk_size": 500,
        "chunk_overlap": 94,
        "k": 4,
        "threshold": 0.55,
    },
]

# 阈值专项标定：在最优切块配置上扫描阈值，同时观察「库外拒答准确率」与「库内误拒率」，
# 约束条件：库内误拒率 <= 5%；在满足约束的阈值中取库外拒答准确率最高者（并列取更高阈值）。
THRESHOLD_SCAN: tuple[float, ...] = (0.30, 0.35, 0.40, 0.45, 0.50)
THRESHOLD_MAX_FALSE_REFUSAL: float = 0.05

# 最佳配置选择用的综合得分权重：Recall 优先（RAG 最怕漏召回），兼顾排序质量与拒答行为
BEST_CONFIG_WEIGHTS: dict = {"recall": 0.45, "ndcg": 0.25, "mrr": 0.10, "refusal": 0.20}

# 统一评测口径：所有配置都按「检索预算 k=4」计算指标（与生产一致），保证跨配置可比。
# 例如 k=5 的配置检索 5 条，但只用 top-4 计算 recall/precision/nDCG；k=3 的配置最多只有 3 条，缺额如实计 0。
EVAL_CUTOFF_K: int = int(BASELINE["k"])

# ---------------------------------------------------------------------------
# 相关性判定口径（金标字符区间 -> chunk 映射）
# 一个 chunk 支撑某个 gold span 的条件（ratio/绝对下限双约束）：
#   overlap >= max(40, min(0.5*span_len, 0.5*chunk_len, 300)) 字符
# 该口径与切块尺寸解耦：金标只需标到源文件字符区间，切换 chunk_size 后自动重新映射。
# ---------------------------------------------------------------------------
MIN_OVERLAP_CHARS: float = 40.0
MAX_REQUIRED_OVERLAP: float = 300.0

# ---------------------------------------------------------------------------
# 运行参数
# ---------------------------------------------------------------------------
EMBED_BATCH_SIZE: int = 64
RANDOM_SEED: int = 42
# 答案级评测抽样：20 条库内（5 类各 4 条）+ 10 条库外
ANSWER_IN_CORPUS_N: int = 20
ANSWER_OUT_CORPUS_N: int = 10
# 单条答案的最长等待时间（秒），超时记 error 并继续
ANSWER_TIMEOUT_S: float = 75.0
