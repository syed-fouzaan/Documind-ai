"""Question answering and query log schemas."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.document import BoundingBox


class QueryRequest(BaseModel):
    """User question against owned documents."""

    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[UUID] | None = None
    rerank: bool | None = None


class Citation(BaseModel):
    """Verified citation pointing to a retrieved document chunk."""

    document_id: UUID
    filename: str
    page_number: int
    chunk_id: UUID
    quoted_text: str
    bboxes: list[BoundingBox] = Field(default_factory=list)


class RetrievalScoreDebug(BaseModel):
    """Separate retrieval and reranking score metadata."""

    chunk_id: UUID
    document_id: UUID
    page_number: int
    vector_score: float | None = None
    keyword_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


class QueryResponse(BaseModel):
    """Structured Q&A response returned by POST /api/v1/query."""

    query_id: UUID
    answer: str
    citations: list[Citation]
    status: Literal["answered", "insufficient_context"]
    retrieval_latency_ms: float
    reranking_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    stage_timings: dict[str, float] = Field(default_factory=dict)
    retrieval_details: list[RetrievalScoreDebug] = Field(default_factory=list)


class QueryLogResponse(BaseModel):
    """Persisted query details returned by GET /api/v1/queries/{id}."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    request_id: str
    user_id: UUID
    question: str
    answer: str
    status: str
    citations_json: list[dict]
    retrieved_chunk_ids: list[str]
    model_identifier: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    retrieval_latency_ms: float
    reranking_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    stage_timings_json: dict[str, float] = Field(default_factory=dict)
    error_status: str | None = None
    created_at: datetime


class QueryLogListResponse(BaseModel):
    """Recent persisted query logs for the authenticated user."""

    queries: list[QueryLogResponse]
    total: int
