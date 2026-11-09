"""MD5 去重：计算文件指纹 + 单文件注册表。

设计要点（按 MVP 约定）：
- 去重键只用「文件 MD5」：上传即算、无需解析、速度快；
- 所有已入库文件的 MD5 统一记录在 data/md5_registry.json 一个文件中；
- 注册表采用「内存缓存 + 原子写盘」，避免并发与断电产生半成品文件；
- 只有入库成功后才写入记录，失败会回滚，保证用户可重试。
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Iterator

from core.config import settings
from core.models import DocumentRecord
from utils.logger import get_logger

log = get_logger(__name__)

REGISTRY_VERSION = 1


def calc_md5(source: bytes | Path | str, chunk_size: int = 1024 * 1024) -> str:
    """计算 MD5。

    - 传入 bytes：直接计算（上传文件走这里）；
    - 传入路径：流式分块读取后计算，大文件不占内存。
    """
    digest = hashlib.md5(usedforsecurity=False)
    if isinstance(source, (str, Path)):
        with open(Path(source), "rb") as file:
            for block in iter(lambda: file.read(chunk_size), b""):
                digest.update(block)
    else:
        digest.update(source)
    return digest.hexdigest()


class Md5Registry:
    """单文件 MD5 注册表。

    文件结构：{"version": 1, "updated_at": "...", "records": {"<md5>": {...}}}
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path or settings.md5_registry_path)
        self._lock = threading.RLock()
        self._records: dict[str, dict] = {}
        self._load()

    # ---------------- 内部：读写 ----------------
    def _load(self) -> None:
        if not self._path.exists():
            log.info("MD5 注册表不存在，创建新文件: %s", self._path)
            self._records = {}
            return
        try:
            with open(self._path, "r", encoding="utf-8") as file:
                payload = json.load(file)
            self._records = dict(payload.get("records", {}))
            log.info("MD5 注册表加载完成: %s 条记录", len(self._records))
        except (json.JSONDecodeError, OSError) as exc:
            backup = self._path.with_name(f"{self._path.name}.corrupt.{datetime.now():%Y%m%d%H%M%S}")
            log.exception("MD5 注册表损坏，已备份到 %s 并重建", backup)
            try:
                os.replace(self._path, backup)
            except OSError:
                log.warning("MD5 注册表损坏且无法备份，直接重建")
            self._records = {}

    def _save(self) -> None:
        """原子写：先写临时文件，再 os.replace 替换，断电不会留下半个 JSON。"""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": REGISTRY_VERSION,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "records": self._records,
        }
        tmp_path = self._path.with_suffix(f"{self._path.suffix}.tmp")
        with open(tmp_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp_path, self._path)

    # ---------------- 对外接口 ----------------
    @property
    def path(self) -> Path:
        return self._path

    def contains(self, file_md5: str) -> bool:
        with self._lock:
            return file_md5 in self._records

    def get(self, file_md5: str) -> dict | None:
        with self._lock:
            record = self._records.get(file_md5)
            return dict(record) if record else None

    def add(self, record: DocumentRecord) -> None:
        """新增一条记录（已存在则覆盖，保持幂等）。"""
        with self._lock:
            self._records[record.file_md5] = record.model_dump(mode="json")
            self._save()
            log.info(
                "MD5 注册表新增记录: md5=%s file=%s chunks=%s",
                record.file_md5,
                record.filename,
                record.chunk_count,
            )

    def remove(self, file_md5: str) -> None:
        """删除记录（入库失败回滚用）。"""
        with self._lock:
            if self._records.pop(file_md5, None) is not None:
                self._save()
                log.info("MD5 注册表回滚记录: md5=%s", file_md5)

    def all(self) -> list[dict]:
        with self._lock:
            return [dict(item) for item in self._records.values()]

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def __iter__(self) -> Iterator[dict]:
        return iter(self.all())

    def reload(self) -> None:
        with self._lock:
            self._load()


_registry: Md5Registry | None = None
_registry_lock = threading.Lock()


def get_registry() -> Md5Registry:
    """进程内单例，避免多处重复加载同一个注册表文件。"""
    global _registry
    with _registry_lock:
        if _registry is None:
            _registry = Md5Registry()
        return _registry
