"""文件读取：字节读取、编码识别、PDF 文本提取。

所有文本最终都以 UTF-8 字符串形式交给下游（归一化 → MD5 → 切块），
TXT 若为 GBK 等编码会在此转成 UTF-8 字符串，写盘时统一 encoding="utf-8"。
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterator

from charset_normalizer import from_bytes
from pypdf import PdfReader

from utils.exceptions import EmptyDocumentError, IngestError
from utils.logger import get_logger

log = get_logger(__name__)

READ_CHUNK_SIZE = 1024 * 1024  # 1MB


def read_file_bytes(path: str | Path) -> bytes:
    """一次性读取文件全部字节（上传文件通常 ≤ 30MB，可接受）。"""
    path = Path(path)
    with open(path, "rb") as file:
        return file.read()


def iter_file_chunks(path: str | Path, chunk_size: int = READ_CHUNK_SIZE) -> Iterator[bytes]:
    """流式分块读取，用于计算大文件 MD5，避免一次性占用内存。"""
    with open(Path(path), "rb") as file:
        while True:
            block = file.read(chunk_size)
            if not block:
                break
            yield block


def decode_text(data: bytes, filename: str = "") -> str:
    """把字节解码为 UTF-8 字符串：优先 UTF-8，其次自动探测（兼容 GBK）。"""
    if not data:
        raise EmptyDocumentError(f"{filename} 是空文件")
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue

    best = from_bytes(data).best()
    if best is None:
        raise IngestError(
            f"{filename} 无法识别文本编码",
            user_message=f"无法识别「{filename}」的文本编码，请另存为 UTF-8 后重试。",
        )
    log.info(
        "文件 %s 非 UTF-8 编码，已按 %s 解码并转为 UTF-8 字符串", filename or "未命名", best.encoding
    )
    return str(best)


def read_text_file(path: str | Path) -> str:
    """读取 TXT 文件并返回 UTF-8 字符串。"""
    path = Path(path)
    return decode_text(read_file_bytes(path), path.name)


def extract_pdf_pages(data: bytes, filename: str = "") -> list[tuple[int, str]]:
    """提取 PDF 每页文本，返回 [(页码, 文本), ...]；页码从 1 开始。"""
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:  # pypdf 解析失败
        log.exception("PDF 解析失败: %s", filename)
        raise IngestError(
            f"PDF 解析失败: {exc}",
            user_message=f"「{filename}」解析失败，文件可能已损坏或不是标准 PDF。",
        ) from exc

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise IngestError(
                f"PDF 已加密: {filename}",
                user_message=f"「{filename}」已加密，暂不支持加密 PDF，请先解除密码后上传。",
            ) from exc

    pages: list[tuple[int, str]] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            pages.append((index, page.extract_text() or ""))
        except Exception:  # 单页失败不影响整体
            log.warning("PDF 第 %s 页文本提取失败: %s", index, filename)
            pages.append((index, ""))
    return pages


def extract_pages(data: bytes, filename: str) -> list[tuple[int | None, str]]:
    """按扩展名提取文本页：PDF 返回真实页码，TXT 页码为 None。"""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_pdf_pages(data, filename)
    if ext == ".txt":
        return [(None, decode_text(data, filename))]
    raise IngestError(
        f"不支持的文件类型: {ext}",
        user_message=f"不支持「{ext}」文件，目前仅支持 PDF 和 TXT。",
    )


def save_upload(data: bytes, file_md5: str, filename: str, upload_dir: Path) -> Path:
    """把原始文件落盘到 data/uploads/{md5}{ext}，便于排查与重建。"""
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / f"{file_md5}{Path(filename).suffix.lower()}"
    if not target.exists():
        target.write_bytes(data)
    return target
