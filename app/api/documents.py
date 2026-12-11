"""Document upload, listing, inspection, and deletion endpoints."""

from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, Response, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.config import Settings, get_settings
from app.core.exceptions import ResourceNotFoundError
from app.db.database import get_db
from app.db.models import Document, DocumentChunk, User
from app.schemas.document import (
    BoundingBox,
    DocumentChunkResponse,
    DocumentChunksResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
)
from app.services.ingestion import create_upload_record, ingest_document, process_document_background

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


def _get_owned_document(db: Session, user_id: UUID, document_id: UUID) -> Document:
    """Fetch a document only if owned by the requesting user, otherwise raise 404."""
    doc = db.scalar(select(Document).where(Document.id == document_id, Document.user_id == user_id))
    if doc is None:
        raise ResourceNotFoundError("Document not found.")
    return doc


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    background: bool = Query(default=False, description="Process PDF asynchronously in a background task."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DocumentUploadResponse | JSONResponse:
    """Upload a PDF document and run ingestion synchronously (201) or asynchronously (202)."""
    content = await file.read()
    if background:
        doc, duplicate, chunk_count = create_upload_record(
            db=db,
            user=current_user,
            filename=file.filename or "",
            content=content,
            settings=settings,
        )
        if duplicate:
            return DocumentUploadResponse(
                document_id=doc.id,
                filename=doc.filename,
                status=doc.status,
                duplicate=True,
                chunk_count=chunk_count,
                error_message=doc.error_message,
            )
        background_tasks.add_task(process_document_background, doc.id, content, settings)
        payload = DocumentUploadResponse(
            document_id=doc.id,
            filename=doc.filename,
            status=doc.status,
            duplicate=False,
            chunk_count=0,
            error_message=None,
        )
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=payload.model_dump(mode="json"))

    doc, duplicate, chunk_count = ingest_document(
        db=db,
        user=current_user,
        filename=file.filename or "",
        content=content,
        settings=settings,
    )
    return DocumentUploadResponse(
        document_id=doc.id,
        filename=doc.filename,
        status=doc.status,
        duplicate=duplicate,
        chunk_count=chunk_count,
        error_message=doc.error_message,
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    """List all documents belonging to the authenticated user."""
    docs = list(
        db.scalars(
            select(Document).where(Document.user_id == current_user.id).order_by(Document.created_at.desc())
        ).all()
    )
    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(d) for d in docs],
        total=len(docs),
    )


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Get metadata and processing status for an owned document."""
    doc = _get_owned_document(db, current_user.id, document_id)
    return DocumentResponse.model_validate(doc)


@router.get("/{document_id}/chunks", response_model=DocumentChunksResponse)
def get_document_chunks(
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentChunksResponse:
    """List extracted chunks for an owned document in sequential order."""
    doc = _get_owned_document(db, current_user.id, document_id)
    chunks = list(
        db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == doc.id, DocumentChunk.user_id == current_user.id)
            .order_by(DocumentChunk.chunk_index.asc())
        ).all()
    )
    return DocumentChunksResponse(
        document_id=doc.id,
        filename=doc.filename,
        chunks=[
            DocumentChunkResponse(
                id=c.id,
                document_id=c.document_id,
                chunk_index=c.chunk_index,
                page_number=c.page_number,
                content=c.content,
                bboxes=[
                    BoundingBox(**b) for b in (c.bboxes_json or []) if {"x0", "y0", "x1", "y1"} <= b.keys()
                ],
            )
            for c in chunks
        ],
    )


@router.get("/{document_id}/file")
def get_document_file(
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Stream the original uploaded PDF for inline citation verification."""
    doc = _get_owned_document(db, current_user.id, document_id)
    path = Path(doc.storage_path) if doc.storage_path else None
    if path is None or not path.exists() or not path.is_file():
        raise ResourceNotFoundError("Stored PDF file not found.")
    return FileResponse(
        path=path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{doc.filename}"'},
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """Delete an owned document, its chunks, and its stored file."""
    doc = _get_owned_document(db, current_user.id, document_id)
    storage_path = doc.storage_path
    db.delete(doc)
    db.commit()

    if storage_path:
        path = Path(storage_path)
        if path.exists() and path.is_file():
            path.unlink(missing_ok=True)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
