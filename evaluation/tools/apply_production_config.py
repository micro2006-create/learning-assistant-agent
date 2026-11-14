"""把评测选出的最优配置落到生产环境（一次性运维脚本，谨慎使用）。

流程（在 dsh1 根目录运行）：
1. 读取 evaluation/results/summary.json 里的 best_config（没有则读 ablation.json）；
2. 备份现有生产索引：chroma_db/ → chroma_db.bak800/（已存在则跳过，并把 md5.txt 一并备份）；
3. 清空 chroma_db/ 与 md5.txt，按最优参数改写 config/chroma.yml（chunk_size / chunk_overlap / k / score_threshold）；
4. 调用项目自己的入库逻辑（rag.vector_store.VectorStoreService.load_document）重建索引；
5. 校验片段总数并用一个库内问题做冒烟检索；
6. 把实际改动与验证结果写入 evaluation/results/production_rebuild.json，供 run_eval 汇总时引用。

示例：
    .venv\\Scripts\\python.exe -m evaluation.tools.apply_production_config
    .venv\\Scripts\\python.exe -m evaluation.tools.apply_production_config --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime

from evaluation.config import RESULTS_DIR, SUMMARY_PATH
from utils.path_tool import get_abs_path

REBUILD_ARTIFACT = os.path.join(RESULTS_DIR, "production_rebuild.json")
BACKUP_DIR = get_abs_path("chroma_db.bak800")
CHROMA_DIR = get_abs_path("chroma_db")
MD5_PATH = get_abs_path("md5.txt")
CONFIG_PATH = get_abs_path("config/chroma.yml")
SMOKE_QUERY = "梯度下降的参数更新公式是什么？"


def _read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _load_best_config() -> dict:
    """从 summary.json / ablation.json 读取最优配置。"""
    if os.path.exists(SUMMARY_PATH):
        summary = _read_json(SUMMARY_PATH)
        best = summary.get("best_config")
        if best:
            return {
                "label": best.get("label", ""),
                "chunk_size": int(best["chunk_size"]),
                "chunk_overlap": int(best["chunk_overlap"]),
                "k": int(best["k"]),
                "threshold": float(best["threshold"]),
            }
    raise FileNotFoundError("找不到 best_config：请先运行 python -m evaluation.run_eval --stage retrieval")


def _current_config() -> dict:
    """读取当前 config/chroma.yml 的线上切块与检索参数。"""
    import yaml

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        content = yaml.safe_load(file) or {}
    return {
        "chunk_size": int(content["chunk_size"]),
        "chunk_overlap": int(content["chunk_overlap"]),
        "k": int(content["k"]),
        "threshold": float(content["score_threshold"]),
    }


def _backup_production() -> str:
    """备份生产索引目录；返回备份路径（已存在则复用）。"""
    if os.path.isdir(BACKUP_DIR):
        print(f"[备份]已存在备份目录，复用：{BACKUP_DIR}")
        return BACKUP_DIR
    shutil.copytree(CHROMA_DIR, BACKUP_DIR)
    if os.path.exists(MD5_PATH):
        shutil.copy2(MD5_PATH, os.path.join(BACKUP_DIR, "md5.txt"))
    print(f"[备份]生产索引已备份到：{BACKUP_DIR}")
    return BACKUP_DIR


def _clear_production() -> None:
    """清空生产向量库目录与 MD5 记录（保留目录本身）。"""
    if os.path.isdir(CHROMA_DIR):
        for name in os.listdir(CHROMA_DIR):
            path = os.path.join(CHROMA_DIR, name)
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
    else:
        os.makedirs(CHROMA_DIR, exist_ok=True)
    with open(MD5_PATH, "w", encoding="utf-8", newline="\n") as file:
        file.write("")
    print("[清理]已清空 chroma_db/ 与 md5.txt")


def _update_config(best: dict) -> dict[str, object]:
    """把最优参数写回 config/chroma.yml，保留原有注释与格式。"""
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        content = file.read()
    changed: dict[str, object] = {}
    mapping = {
        "chunk_size": int(best["chunk_size"]),
        "chunk_overlap": int(best["chunk_overlap"]),
        "k": int(best["k"]),
        "score_threshold": float(best["threshold"]),
    }
    for key, value in mapping.items():
        if key == "score_threshold":
            text_value = f"{value:g}"
        else:
            text_value = str(value)
        new_content, count = re.subn(rf"(?m)^{key}:\s*.*$", f"{key}: {text_value}", content)
        if count == 0:
            raise ValueError(f"config/chroma.yml 中找不到 {key}")
        if new_content != content:
            changed[key] = value
            content = new_content
    with open(CONFIG_PATH, "w", encoding="utf-8", newline="\n") as file:
        file.write(content)
    print(f"[配置]已更新 config/chroma.yml：{changed if changed else '无变化'}")
    return changed


def _run_child(code: str, label: str):
    """在独立子进程中执行代码并解析 ``@@<json>`` 行。

    必须用子进程：config/chroma.yml 刚被改写，而当前进程的 utils.config_handler 已在导入时
    缓存了旧配置；子进程会重新读取 yml，确保重建索引使用的就是新参数。
    """
    import subprocess

    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=get_abs_path(""),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("@@"):
            payload = json.loads(line[2:])
    if payload is None:
        raise RuntimeError(f"{label} 子进程执行失败：\nSTDOUT:{proc.stdout[-1200:]}\nSTDERR:{proc.stderr[-1200:]}")
    return payload


_REBUILD_CODE = r"""
import json
from rag.vector_store import VectorStoreService

service = VectorStoreService()
stats = service.load_document()
print("@@" + json.dumps({"stats": stats, "count": service.count()}, ensure_ascii=False))
"""

_SMOKE_CODE = r"""
import json
import os

from rag.rag_service import RagService

service = RagService()
hits = service.vector_store.similarity_search("梯度下降的参数更新公式是什么？", k=4)
rows = [
    {
        "score": round(float(score), 4),
        "filename": os.path.basename(str((document.metadata or {}).get("source", ""))),
        "snippet": str(document.page_content)[:80].replace("\n", " "),
    }
    for document, score in hits
]
print("@@" + json.dumps(rows, ensure_ascii=False))
"""


def _rebuild() -> tuple[dict, int]:
    """在子进程中调用项目自己的入库逻辑重建索引，返回 (入库统计, 片段总数)。"""
    payload = _run_child(_REBUILD_CODE, "重建索引")
    print(f"[重建]入库统计：{payload['stats']}，片段总数：{payload['count']}")
    return payload["stats"], int(payload["count"])


def _smoke_search() -> list[dict]:
    """用库内问题做一次冒烟检索，验证重建后的库可召回。"""
    rows = _run_child(_SMOKE_CODE, "冒烟检索")
    print(f"[冒烟]query={SMOKE_QUERY}")
    for row in rows:
        # 控制台可能是 GBK：只打印 GBK 可编码的字段，片段正文里的特殊符号留在产物 JSON 中
        print(f"       {row['score']:.4f}  {row['filename']}")
    if not rows:
        print("[冒烟][告警]检索结果为空，请检查入库与阈值配置")
    return rows


def main(argv: list[str] | None = None) -> int:
    """命令入口。"""
    parser = argparse.ArgumentParser(description="把评测最优配置落到生产并重建索引")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不修改任何文件")
    args = parser.parse_args(argv)

    best = _load_best_config()
    current = _current_config()
    print(f"[计划]当前线上：{current}")
    print(f"[计划]最优配置：{best}")
    if args.dry_run:
        print("[dry-run]未修改任何文件")
        return 0

    backup = _backup_production()
    _clear_production()
    changed = _update_config(best)
    stats, count = _rebuild()
    smoke = _smoke_search()

    artifact = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "backup_path": backup,
        "previous_config": current,
        "applied_config": {
            "chunk_size": int(best["chunk_size"]),
            "chunk_overlap": int(best["chunk_overlap"]),
            "k": int(best["k"]),
            "threshold": float(best["threshold"]),
        },
        "changed": changed,
        "ingest_stats": stats,
        "production_chunks": count,
        "smoke_query": SMOKE_QUERY,
        "smoke_hits": smoke,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(REBUILD_ARTIFACT, "w", encoding="utf-8") as file:
        json.dump(artifact, file, ensure_ascii=False, indent=2)
    print(f"[产物]{REBUILD_ARTIFACT}")
    return 0 if count > 0 and smoke else 1


if __name__ == "__main__":
    sys.exit(main())
