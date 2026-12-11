"""Document management schemas."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class BoundingBox(BaseModel):
    """Normalized [0, 1] coordinates on a PDF page."""

    x0: float
    y0: float
    x1: float
    y1: float


class DocumentResponse(BaseModel):
    """Document metadata and ingestion status."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    filename: str
    file_hash: str
    status: str
    error_message: str | None = None
    ingestion_duration_ms: float | None = None
    created_at: datetime
    processed_at: datetime | None = None


class DocumentUploadResponse(BaseModel):
    """Response returned after document upload and ingestion trigger."""

    document_id: UUID
    filename: str
    status: str
    duplicate: bool = False
    chunk_count: int = 0
    error_message: str | None = None


class DocumentListResponse(BaseModel):
    """Paginated or full list of a user's documents."""

    documents: list[DocumentResponse]
    total: int


class DocumentChunkResponse(BaseModel):
    """Single extracted chunk belonging to a document."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    chunk_index: int
    page_number: int
    content: str
    bboxes: list[BoundingBox] = Field(default_factory=list)


class DocumentChunksResponse(BaseModel):
    """List of chunks for a specific document."""

    document_id: UUID
    filename: str
    chunks: list[DocumentChunkResponse]
