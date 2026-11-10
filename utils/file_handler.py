"""文件 IO：MD5、目录扫描、PDF / TXT 解析（保留页码，供回答引用）。"""

import hashlib
import os
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from utils.logger_handler import logger

READ_CHUNK_SIZE = 1024 * 1024  # 1MB


def get_file_md5_hex(filepath: str) -> str:
    """计算文件 MD5（分块读取，大文件不占内存）。"""
    digest = hashlib.md5(usedforsecurity=False)
    with open(filepath, "rb") as file:
        while block := file.read(READ_CHUNK_SIZE):
            digest.update(block)
    return digest.hexdigest()


def listdir_with_allowed_type(path: str, allowed_types: tuple[str, ...]) -> list[str]:
    """返回目录内指定后缀的文件（不递归，按文件名排序）。"""
    if not os.path.isdir(path):
        logger.error("[文件扫描]目录不存在: %s", path)
        return []
    allowed = tuple(f".{item.lstrip('.').lower()}" for item in allowed_types)
    return [
        os.path.join(path, name)
        for name in sorted(os.listdir(path))
        if os.path.isfile(os.path.join(path, name)) and name.lower().endswith(allowed)
    ]


def _read_text(filepath: str) -> str:
    """读取文本：优先 UTF-8，其次 GBK（Windows 记事本常见编码）。"""
    data = Path(filepath).read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    logger.warning("[文本读取]无法识别编码，按 UTF-8 忽略错误读取: %s", filepath)
    return data.decode("utf-8", errors="ignore")


def txt_loader(filepath: str) -> list[Document]:
    text = _read_text(filepath).replace("\x00", "")
    if not text.strip():
        return []
    return [Document(page_content=text, metadata={"source": filepath, "page": 0})]


def pdf_loader(filepath: str) -> list[Document]:
    """按页解析 PDF，页码从 1 开始；扫描件（无文字层）返回空列表。"""
    try:
        reader = PdfReader(filepath)
        if reader.is_encrypted:
            reader.decrypt("")
    except Exception as exc:
        logger.error("[PDF解析]打开失败: %s -> %s", filepath, exc)
        return []

    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").replace("\x00", "")
        except Exception as exc:
            logger.warning("[PDF解析]第 %s 页提取失败: %s -> %s", page_number, filepath, exc)
            continue
        if text.strip():
            documents.append(Document(page_content=text, metadata={"source": filepath, "page": page_number}))
    return documents


def get_file_documents(filepath: str) -> list[Document]:
    """按后缀选择解析器。"""
    suffix = Path(filepath).suffix.lower()
    if suffix == ".pdf":
        return pdf_loader(filepath)
    if suffix == ".txt":
        return txt_loader(filepath)
    logger.warning("[解析]不支持的文件类型: %s", filepath)
    return []


def save_upload_bytes(data: bytes, filename: str, target_dir: str) -> str:
    """把上传内容保存到知识库目录；同名文件自动加序号，返回保存路径。"""
    os.makedirs(target_dir, exist_ok=True)
    name = os.path.basename(filename) or "未命名.txt"
    stem, suffix = os.path.splitext(name)
    target = os.path.join(target_dir, name)
    index = 1
    while os.path.exists(target):
        target = os.path.join(target_dir, f"{stem}_{index}{suffix}")
        index += 1
    with open(target, "wb") as file:
        file.write(data)
    return target
