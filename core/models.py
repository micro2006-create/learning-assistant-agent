"""全项目数据模型（pydantic），统一类型、避免裸 dict 满天飞。"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


# ---------------- 枚举 ----------------
class DocumentStatus(str, Enum):
    PENDING = "pending"
    INDEXING = "indexing"
    READY = "ready"
    FAILED = "failed"


class IngestStatus(str, Enum):
    ADDED = "added"
    DUPLICATE = "duplicate"
    FAILED = "failed"


class QuestionType(str, Enum):
    SINGLE_CHOICE = "single_choice"
    TRUE_FALSE = "true_false"
    FILL_BLANK = "fill_blank"


# ---------------- 文档与入库 ----------------
class DocumentRecord(BaseModel):
    """MD5 注册表中的一条记录。"""

    doc_id: str
    file_md5: str
    filename: str
    size_bytes: int
    ext: str
    chunk_count: int = 0
    status: DocumentStatus = DocumentStatus.READY
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class Chunk(BaseModel):
    """切块结果。"""

    chunk_id: str
    doc_id: str
    filename: str
    text: str
    page: int | None = None
    chunk_index: int = 0


class RetrievedChunk(Chunk):
    """检索结果（带相似度与引用编号）。"""

    score: float = 0.0
    label: str = ""  # 形如 S1、S2
    embedding: list[float] | None = Field(default=None, exclude=True)  # MMR 用，不参与序列化


class Citation(BaseModel):
    """答案引用的来源。"""

    label: str
    doc_id: str
    filename: str
    page: int | None = None
    chunk_index: int = 0
    quote: str = ""
    score: float = 0.0


class Answer(BaseModel):
    """一次问答的完整结果。"""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    confidence: float = 0.0
    trace_id: str = ""
    prompt_version: str = ""
    latency_ms: int = 0


class IngestResult(BaseModel):
    """单个文件的上传结果。"""

    filename: str
    status: IngestStatus
    message: str = ""
    doc_id: str = ""
    chunk_count: int = 0


# ---------------- 出题 / 批改 ----------------
class QuizQuestion(BaseModel):
    id: str
    type: QuestionType = QuestionType.SINGLE_CHOICE
    stem: str
    options: list[str] = Field(default_factory=list)
    answer_key: str = ""
    explanation: str = ""
    source_labels: list[str] = Field(default_factory=list)


class Quiz(BaseModel):
    quiz_id: str
    topic: str
    questions: list[QuizQuestion]
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def to_public(self) -> dict:
        """返回给用户/模型的题面：不含标准答案。"""
        return {
            "quiz_id": self.quiz_id,
            "topic": self.topic,
            "questions": [
                {
                    "id": q.id,
                    "type": q.type.value,
                    "stem": q.stem,
                    "options": q.options,
                }
                for q in self.questions
            ],
        }


class GradeItem(BaseModel):
    question_id: str
    stem: str
    user_answer: str
    correct_answer: str
    is_correct: bool
    explanation: str = ""
    source_labels: list[str] = Field(default_factory=list)


class GradeResult(BaseModel):
    quiz_id: str
    total: int
    correct_count: int
    score: float  # 0~100
    items: list[GradeItem] = Field(default_factory=list)
    summary: str = ""
