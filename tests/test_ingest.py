"""入库链路测试（不触发真实 API：只覆盖去重、类型、空文本等分支）。"""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_openai", reason="需要安装依赖后运行")

from core.dedup import Md5Registry, calc_md5  # noqa: E402
from core.ingest import ingest_file  # noqa: E402
from core.models import DocumentRecord, IngestStatus  # noqa: E402


@pytest.fixture()
def registry(tmp_path, monkeypatch):
    reg = Md5Registry(tmp_path / "md5.json")
    monkeypatch.setattr("core.ingest.get_registry", lambda: reg)
    return reg


def test_duplicate_short_circuit(registry) -> None:
    data = b"%PDF-1.4 duplicate-test"
    md5 = calc_md5(data)
    registry.add(
        DocumentRecord(doc_id=f"doc_{md5[:16]}", file_md5=md5, filename="旧文件.pdf", size_bytes=len(data), ext=".pdf")
    )

    result = ingest_file(data, "新名字.pdf")
    assert result.status == IngestStatus.DUPLICATE
    assert result.doc_id == f"doc_{md5[:16]}"


def test_unsupported_extension(registry) -> None:
    result = ingest_file(b"data", "note.md")
    assert result.status == IngestStatus.FAILED
    assert "不支持" in result.message


def test_empty_text_rejected(registry) -> None:
    result = ingest_file(b"too short", "empty.txt")
    assert result.status == IngestStatus.FAILED
    assert "文本" in result.message
