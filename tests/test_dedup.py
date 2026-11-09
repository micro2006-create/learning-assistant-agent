"""MD5 计算与单文件注册表测试（不依赖网络与 API）。"""

from __future__ import annotations

import hashlib
import json

from core.dedup import Md5Registry, calc_md5
from core.models import DocumentRecord


def _record(md5: str, filename: str = "a.txt") -> DocumentRecord:
    return DocumentRecord(
        doc_id=f"doc_{md5[:16]}",
        file_md5=md5,
        filename=filename,
        size_bytes=10,
        ext=".txt",
        chunk_count=1,
    )


def test_calc_md5_bytes() -> None:
    assert calc_md5(b"hello") == hashlib.md5(b"hello").hexdigest()


def test_calc_md5_path(tmp_path) -> None:
    file_path = tmp_path / "demo.txt"
    file_path.write_bytes(b"hello world")
    assert calc_md5(file_path) == calc_md5(b"hello world")


def test_registry_add_contains_remove(tmp_path) -> None:
    registry = Md5Registry(tmp_path / "md5.json")
    md5 = calc_md5(b"content")
    assert not registry.contains(md5)

    registry.add(_record(md5))
    assert registry.contains(md5)
    assert registry.get(md5)["filename"] == "a.txt"
    assert registry.count() == 1

    registry.remove(md5)
    assert not registry.contains(md5)


def test_registry_persist_and_reload(tmp_path) -> None:
    path = tmp_path / "md5.json"
    md5 = calc_md5(b"persist")
    Md5Registry(path).add(_record(md5))

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert md5 in payload["records"]
    assert not path.with_suffix(".json.tmp").exists()

    reloaded = Md5Registry(path)
    assert reloaded.contains(md5)


def test_registry_corrupt_recovery(tmp_path) -> None:
    path = tmp_path / "md5.json"
    path.write_text("{ 这不是合法 JSON", encoding="utf-8")
    registry = Md5Registry(path)
    assert registry.count() == 0
    assert any(tmp_path.glob("md5.json.corrupt.*"))


def test_utf8_content_preserved(tmp_path) -> None:
    path = tmp_path / "md5.json"
    registry = Md5Registry(path)
    md5 = calc_md5("中文内容".encode("utf-8"))
    registry.add(_record(md5, filename="机器学习.pdf"))
    assert "机器学习" in path.read_text(encoding="utf-8")
