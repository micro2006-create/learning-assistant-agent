"""端到端冒烟测试：真实调用百炼 API，验证完整链路。

覆盖：TXT/PDF 入库 → MD5 去重 → 检索 → 带引用问答 → 库外拒答 → 出题 → 判分 → 解析。

特点：
- 使用独立的 .smoke/ 临时数据目录，不会污染正式知识库（data/）；
- 每次运行前自动清空，可反复执行；
- 会消耗少量 API 额度（约 6~8 次模型调用）。

用法：
    python scripts/smoke_e2e.py

前置条件：.env 中已配置 LLM_API_KEY（EMBEDDING_API_KEY 留空时自动复用）。
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import settings  # noqa: E402

# ---------------- 隔离数据目录（必须在导入业务模块前完成） ----------------
SMOKE_DIR = ROOT / ".smoke"
shutil.rmtree(SMOKE_DIR, ignore_errors=True)
settings.data_dir = SMOKE_DIR
settings.upload_dir = SMOKE_DIR / "uploads"
settings.chroma_dir = SMOKE_DIR / "chroma"
settings.md5_registry_path = SMOKE_DIR / "md5_registry.json"
settings.collection_name = "smoke_chunks"
settings.log_level_console = "WARNING"
settings.ensure_dirs()

from core.agent import get_assistant  # noqa: E402
from core.dedup import get_registry  # noqa: E402
from core.ingest import ingest_file  # noqa: E402
from core.models import IngestStatus  # noqa: E402
from core.quiz import explain_quiz, generate_quiz, grade_quiz  # noqa: E402
from core.retrieval import retrieve  # noqa: E402
from utils.logger import setup_logging  # noqa: E402

setup_logging(settings)

PASS = 0
FAIL = 0

TXT_CONTENT = """机器学习基础笔记

第一章 监督学习
监督学习是指利用带标签的数据训练模型，让模型学习输入到输出的映射关系。
训练集用于拟合参数，验证集用于调参，测试集用于最终评估。

第二章 梯度下降
梯度下降是一种迭代优化算法，用于最小化损失函数。其基本思想是计算损失函数对参数的梯度，
然后沿着梯度的反方向更新参数。参数更新公式为：参数 = 参数 - 学习率 × 梯度。

第三章 学习率
学习率决定每次参数更新的步长。学习率过小会导致收敛缓慢；学习率过大会导致震荡甚至发散。

第四章 过拟合
过拟合指模型在训练集上表现好、测试集上表现差。缓解方法包括增加数据、正则化与早停。
"""

PDF_PAGES = [
    [
        "深度学习补充讲义",
        "",
        "一、神经元",
        "神经元接收多个输入，加权求和后加偏置，再经过激活函数得到输出。",
        "",
        "二、反向传播",
        "反向传播利用链式法则从输出层向输入层逐层计算梯度，是训练深度网络的核心方法。",
    ],
    [
        "三、激活函数",
        "常见激活函数包括 Sigmoid、Tanh 和 ReLU。ReLU 能缓解梯度消失问题。",
        "",
        "四、批量归一化",
        "批量归一化对每层输入做标准化，可以加速训练并提升稳定性。",
    ],
]


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"PASS  {name}  {detail}")
    else:
        FAIL += 1
        print(f"FAIL  {name}  {detail}")


def build_pdf(path: Path) -> bool:
    """生成中文测试 PDF；reportlab 未安装或字体缺失时返回 False。"""
    font_path = Path(r"C:\Windows\Fonts\simhei.ttf")
    if not font_path.exists():
        return False
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfgen import canvas
    except ImportError:
        return False

    pdfmetrics.registerFont(TTFont("SimHei", str(font_path)))
    pdf = canvas.Canvas(str(path), pagesize=A4)
    for page_lines in PDF_PAGES:
        pdf.setFont("SimHei", 13)
        y = 800
        for line in page_lines:
            pdf.drawString(60, y, line)
            y -= 28
        pdf.showPage()
    pdf.save()
    return True


def main() -> int:
    problems = settings.validate_required()
    if problems:
        print("无法执行冒烟测试：" + "；".join(problems))
        print("请复制 .env.example 为 .env 并填写 LLM_API_KEY 后重试。")
        return 2

    print(f"临时数据目录：{SMOKE_DIR}\n")

    # ---------- 1. 入库 TXT ----------
    txt_bytes = TXT_CONTENT.encode("utf-8")
    r_txt = ingest_file(txt_bytes, "机器学习基础笔记.txt")
    check("TXT 入库", r_txt.status == IngestStatus.ADDED, f"chunks={r_txt.chunk_count}")

    # ---------- 2. 入库 PDF（可选） ----------
    has_pdf = False
    try:
        pdf_path = SMOKE_DIR / "深度学习补充讲义.pdf"
        if build_pdf(pdf_path):
            r_pdf = ingest_file(pdf_path.read_bytes(), "深度学习补充讲义.pdf")
            has_pdf = r_pdf.status == IngestStatus.ADDED
            check("PDF 入库", has_pdf, f"chunks={r_pdf.chunk_count}")
        else:
            print("SKIP  PDF 入库（未安装 reportlab 或缺少中文字体，跳过 PDF 用例）")
    except Exception as exc:  # PDF 用例失败不影响 TXT 链路结论
        check("PDF 入库", False, str(exc))

    # ---------- 3. MD5 去重 ----------
    r_dup = ingest_file(txt_bytes, "机器学习基础笔记-改名.txt")
    check("重复文件被 MD5 拦截", r_dup.status == IngestStatus.DUPLICATE, r_dup.message)

    # ---------- 4. 检索 ----------
    hits = retrieve("学习率过大会导致什么后果？")
    check("检索命中知识库", len(hits) > 0, f"{len(hits)} 条，top={hits[0].filename} {hits[0].score:.3f}" if hits else "")

    # ---------- 5. 库内问答（带引用） ----------
    assistant = get_assistant()
    ans1 = assistant.ask("梯度下降的基本思想是什么？学习率过大会有什么后果？")
    check("库内问答有答案", len(ans1.answer) > 30, ans1.answer[:60].replace("\n", " "))
    check("库内问答有引用", len(ans1.citations) > 0, f"{[c.label for c in ans1.citations]} 置信度={ans1.confidence}")
    if ans1.citations:
        c = ans1.citations[0]
        check("引用可溯源", bool(c.filename) and bool(c.quote), f"《{c.filename}》")

    # ---------- 5b. PDF 引用带页码 ----------
    if has_pdf:
        ans_pdf = assistant.ask("反向传播算法利用什么法则计算梯度？")
        pdf_cites = [c for c in ans_pdf.citations if c.filename.endswith(".pdf")]
        check(
            "PDF 引用带页码",
            len(pdf_cites) > 0 and pdf_cites[0].page is not None,
            f"《{pdf_cites[0].filename}》第{pdf_cites[0].page}页" if pdf_cites else "无 PDF 引用",
        )

    # ---------- 6. 库外问答必须拒答 ----------
    ans2 = assistant.ask("什么是量子纠缠？请给出定义。")
    check("库外问题拒答", ans2.refused is True, ans2.answer[:50].replace("\n", " "))

    # ---------- 7. 出题 ----------
    chunks = retrieve("梯度下降 学习率")
    quiz = generate_quiz("梯度下降与学习率", chunks, num_questions=3, difficulty="简单", question_type="single_choice")
    check("出题成功", len(quiz.questions) == 3, f"quiz_id={quiz.quiz_id}")

    # ---------- 8. 判分 ----------
    correct_answers = {q.id: q.answer_key for q in quiz.questions}
    grade = grade_quiz(quiz, correct_answers)
    check("全对判分", grade.correct_count == grade.total, f"{grade.correct_count}/{grade.total} 得分 {grade.score}")

    wrong_answers = dict(correct_answers)
    first = quiz.questions[0]
    wrong_answers[first.id] = "D" if first.answer_key != "D" else "A"
    grade2 = grade_quiz(quiz, wrong_answers)
    check("错题判分", grade2.correct_count == grade.total - 1, f"{grade2.correct_count}/{grade2.total} 得分 {grade2.score}")

    # ---------- 9. 解析 ----------
    explanation = explain_quiz(quiz, [first.id])
    check("解析含答案与依据", "标准答案" in explanation and "解析" in explanation)

    registry = get_registry()
    print(f"\n注册表记录：{registry.count()} 条（隔离目录，不影响正式知识库）")
    print(f"结果：PASS={PASS} FAIL={FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
