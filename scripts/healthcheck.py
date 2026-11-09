"""启动自检：配置 / 模型连通性 / 向量库一致性 / 目录与编码。

用法：
    python scripts/healthcheck.py
    或 python -m scripts.healthcheck
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import settings  # noqa: E402
from utils.logger import get_logger, setup_logging  # noqa: E402

log = get_logger(__name__)

PASS = "✅"
FAIL = "❌"
WARN = "⚠️"


def _check_config() -> tuple[bool, str]:
    problems = settings.validate_required()
    if problems:
        return False, "；".join(problems)
    return True, "配置完整"


def _check_llm() -> tuple[bool, str]:
    from core.factory import ping_llm

    reply = ping_llm()
    return True, f"LLM 连通，模型回复：{reply}"


def _check_embedding() -> tuple[bool, str]:
    from core.factory import ping_embedding

    dims = ping_embedding()
    if dims != settings.embedding_dims:
        return False, f"嵌入维度不一致：返回 {dims}，配置 {settings.embedding_dims}"
    return True, f"嵌入模型连通，维度 {dims}"


def _check_vectorstore() -> tuple[bool, str]:
    from core.vectorstore import check_fingerprint, count

    ok, message = check_fingerprint()
    return ok, f"{message}（当前片段数：{count()}）"


def _check_dirs() -> tuple[bool, str]:
    settings.ensure_dirs()
    probe = settings.data_dir / ".healthcheck.tmp"
    probe.write_text("中文编码自检 UTF-8", encoding="utf-8")
    content = probe.read_text(encoding="utf-8")
    probe.unlink(missing_ok=True)
    if content != "中文编码自检 UTF-8":
        return False, "UTF-8 读写校验失败"
    return True, "数据目录可写，UTF-8 读写正常"


def _check_registry() -> tuple[bool, str]:
    from core.dedup import get_registry

    registry = get_registry()
    return True, f"MD5 注册表可读：{registry.count()} 条记录（{registry.path}）"


CHECKS = [
    ("配置完整性", _check_config),
    ("目录与编码", _check_dirs),
    ("MD5 注册表", _check_registry),
    ("LLM 连通性", _check_llm),
    ("嵌入模型连通性", _check_embedding),
    ("向量库一致性", _check_vectorstore),
]


def main() -> int:
    settings.ensure_dirs()
    setup_logging(settings)
    print(f"\n=== {settings.app_name} 启动自检（v{settings.app_version}）===\n")

    failed = 0
    for name, checker in CHECKS:
        try:
            ok, message = checker()
        except Exception as exc:  # 自检失败也要继续跑完
            ok, message = False, f"{type(exc).__name__}: {exc}"
            log.exception("自检项目失败: %s", name)
        print(f"{PASS if ok else FAIL} {name}：{message}")
        if not ok:
            failed += 1

    print()
    if failed:
        print(f"{FAIL} 自检未通过（{failed} 项失败），请修复后再启动。")
        return 1
    print(f"{PASS} 全部检查通过，可以启动应用：streamlit run app/streamlit_app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
