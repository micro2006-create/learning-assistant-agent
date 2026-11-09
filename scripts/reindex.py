"""重建向量库：更换嵌入模型 / 维度 / 切块参数后执行。

用法：
    python scripts/reindex.py

流程：遍历 MD5 注册表 → 用 uploads 中的原始文件重新解析、切块、向量化 →
按 doc_id 覆盖写入 Chroma → 刷新嵌入模型指纹 → 更新注册表片段数。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.chunking import split_pages  # noqa: E402
from core.config import settings  # noqa: E402
from core.dedup import get_registry  # noqa: E402
from core.factory import get_embeddings  # noqa: E402
from core.file_io import extract_pages  # noqa: E402
from core.models import DocumentRecord  # noqa: E402
from core.vectorstore import add_chunks, delete_by_doc, update_fingerprint  # noqa: E402
from utils.logger import get_logger, setup_logging  # noqa: E402
from utils.text import normalize_text  # noqa: E402

log = get_logger(__name__)


def main() -> int:
    settings.ensure_dirs()
    setup_logging(settings)
    registry = get_registry()
    records = registry.all()
    if not records:
        print("注册表为空，无需重建。")
        return 0

    embedder = get_embeddings()
    success, skipped, failed = 0, 0, 0
    for index, record in enumerate(records, start=1):
        try:
            item = DocumentRecord(**record)
            path = settings.upload_dir / f"{item.file_md5}{item.ext}"
            print(f"[{index}/{len(records)}] 重建 {item.filename} …", end=" ")
            if not path.exists():
                print("跳过（原始文件缺失）")
                skipped += 1
                continue

            data = path.read_bytes()
            pages = [(page, normalize_text(text)) for page, text in extract_pages(data, item.filename)]
            chunks = split_pages(item.doc_id, item.filename, pages)
            if not chunks:
                print("跳过（无有效文本）")
                skipped += 1
                continue

            embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
            delete_by_doc(item.doc_id)
            add_chunks(chunks, embeddings)
            item.chunk_count = len(chunks)
            registry.add(item)
            print(f"完成（{len(chunks)} 片段）")
            success += 1
        except Exception:
            failed += 1
            print("失败")
            log.exception("重建失败: %s", record.get("filename"))

    update_fingerprint()
    print(f"\n重建结束：成功 {success}，跳过 {skipped}，失败 {failed}")
    print(f"当前嵌入模型指纹：{settings.embedding_provider}:{settings.embedding_model}:{settings.embedding_dims}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
