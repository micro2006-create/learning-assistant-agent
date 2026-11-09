"""入库编排：校验 → MD5 去重 → 解析 → 切块 → 向量化 → 写入 → 登记。

流程顺序与失败处理（对应设计文档）：
1. 后缀/大小校验（廉价，先做）；
2. 计算文件 MD5，查注册表，重复直接返回（不解析、不调 API）；
3. 提取文本并归一化，空文本/扫描件拦截；
4. 切块 → 向量化 → 写 Chroma；
5. 全部成功后才写 MD5 注册表；任一步失败则删除已写向量并回滚。
"""

from __future__ import annotations

from pathlib import Path

from core.chunking import split_pages
from core.config import settings
from core.dedup import calc_md5, get_registry
from core.factory import get_embeddings
from core.file_io import extract_pages, save_upload
from core.models import DocumentRecord, DocumentStatus, IngestResult, IngestStatus
from core.vectorstore import add_chunks, delete_by_doc
from utils.exceptions import AppError, EmptyDocumentError, FileTooLargeError, IngestError, UnsupportedFileError
from utils.logger import get_logger, set_trace_id
from utils.text import clean_filename, normalize_text

log = get_logger(__name__)

MIN_TEXT_CHARS = 50  # 有效字符数低于此值视为无有效文本（扫描件/空文件）


def _validate(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise UnsupportedFileError(
            f"不支持的文件类型: {ext}",
            user_message=f"「{filename}」类型不支持，目前仅支持 PDF 和 TXT。",
        )
    if len(data) > settings.max_file_bytes:
        raise FileTooLargeError(
            f"文件过大: {len(data)} bytes",
            user_message=f"「{filename}」超过 {settings.max_file_mb}MB 上限，请压缩或拆分后上传。",
        )
    return ext


def ingest_file(data: bytes, filename: str, trace_id: str | None = None) -> IngestResult:
    """处理一个上传文件，返回入库结果（重复 / 成功 / 失败）。"""
    filename = clean_filename(filename)
    set_trace_id(trace_id)
    log.info("开始处理上传文件: %s size=%s bytes", filename, len(data))

    registry = get_registry()
    try:
        _validate(filename, data)
        file_md5 = calc_md5(data)
        log.debug("文件 MD5: %s (%s)", file_md5, filename)

        # ---------- 去重：注册表命中直接返回 ----------
        existing = registry.get(file_md5)
        if existing:
            log.info("命中重复文件，跳过入库: %s md5=%s", filename, file_md5)
            return IngestResult(
                filename=filename,
                status=IngestStatus.DUPLICATE,
                doc_id=str(existing.get("doc_id", "")),
                chunk_count=int(existing.get("chunk_count", 0)),
                message=f"该文件已存在（{existing.get('filename', '')}），本次未重复入库。",
            )

        # ---------- 解析与切块 ----------
        pages = [(page, normalize_text(text)) for page, text in extract_pages(data, filename)]
        total_chars = sum(len(text) for _, text in pages)
        if total_chars < MIN_TEXT_CHARS:
            raise EmptyDocumentError(
                f"有效文本不足: {total_chars} 字符",
                user_message=f"「{filename}」没有可提取的文本，可能是扫描版 PDF 或空文件，暂不支持。",
            )

        doc_id = f"doc_{file_md5[:16]}"
        chunks = split_pages(doc_id, filename, pages)
        if not chunks:
            raise EmptyDocumentError(
                "切块结果为空",
                user_message=f"「{filename}」没有可入库的文本片段。",
            )
        log.info("解析完成: %s pages=%s chunks=%s chars=%s", filename, len(pages), len(chunks), total_chars)

        # ---------- 向量化 ----------
        embedder = get_embeddings()
        try:
            embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
        except Exception as exc:
            log.exception("向量化失败: %s", filename)
            raise IngestError(
                f"向量化失败: {exc}",
                user_message=f"「{filename}」向量化失败，请检查网络或嵌入模型配置后重试。",
            ) from exc

        dims = len(embeddings[0]) if embeddings else 0
        if dims != settings.embedding_dims:
            raise IngestError(
                f"向量维度不匹配: 返回={dims} 配置={settings.embedding_dims}",
                user_message="嵌入模型返回的向量维度与配置不一致，请检查 EMBEDDING_MODEL / EMBEDDING_DIMS。",
            )

        # ---------- 写入向量库（失败回滚） ----------
        try:
            add_chunks(chunks, embeddings)
        except Exception as exc:
            log.exception("写入向量库失败，执行回滚: %s", filename)
            delete_by_doc(doc_id)
            raise IngestError(
                f"写入向量库失败: {exc}",
                user_message=f"「{filename}」写入知识库失败，请稍后重试。",
            ) from exc

        # ---------- 落盘原始文件 + 登记 MD5（成功后才登记） ----------
        record = DocumentRecord(
            doc_id=doc_id,
            file_md5=file_md5,
            filename=filename,
            size_bytes=len(data),
            ext=Path(filename).suffix.lower(),
            chunk_count=len(chunks),
            status=DocumentStatus.READY,
        )
        try:
            save_upload(data, file_md5, filename, settings.upload_dir)
            registry.add(record)
        except Exception as exc:
            log.exception("落盘或登记 MD5 失败，回滚向量: %s", filename)
            delete_by_doc(doc_id)
            raise IngestError(
                f"登记入库信息失败: {exc}",
                user_message="入库登记失败，已回滚本次写入，请稍后重试。",
            ) from exc

        log.info("入库成功: %s doc_id=%s chunks=%s", filename, doc_id, len(chunks))
        return IngestResult(
            filename=filename,
            status=IngestStatus.ADDED,
            doc_id=doc_id,
            chunk_count=len(chunks),
            message=f"已入库，共 {len(chunks)} 个片段。",
        )
    except AppError as exc:
        log.warning("文件处理失败: %s -> %s", filename, exc)
        return IngestResult(filename=filename, status=IngestStatus.FAILED, message=exc.user_message)
    except Exception as exc:  # 兜底，避免整页崩溃
        log.exception("文件处理出现未预期异常: %s", filename)
        return IngestResult(
            filename=filename,
            status=IngestStatus.FAILED,
            message=f"「{filename}」处理失败，请查看日志或稍后重试。",
        )
