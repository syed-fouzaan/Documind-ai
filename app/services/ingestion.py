"""End-to-end document validation, deduplication, storage, and ingestion orchestration."""

import hashlib
import logging
import time
from pathlib import Path
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import BadRequestError, PayloadTooLargeError
from app.db.models import Document, DocumentChunk, User, utc_now
from app.services.chunking import chunk_pages
from app.services.embeddings import EmbeddingProvider, get_embedding_provider
from app.services.extraction import extract_pdf

logger = logging.getLogger("documind.ingestion")

PDF_MAGIC_HEADER = b"%PDF-"


def validate_pdf_upload(filename: str, content: bytes, max_size_bytes: int) -> None:
    """Validate uploaded filename extension, size limit, and PDF magic bytes."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise BadRequestError("Only PDF files (.pdf) are supported.")
    if len(content) == 0:
        raise BadRequestError("Uploaded file is empty.")
    if len(content) > max_size_bytes:
        raise PayloadTooLargeError("Uploaded file exceeds the maximum allowed size.")
    if PDF_MAGIC_HEADER not in content[:1024]:
        raise BadRequestError("Uploaded file does not have a valid PDF signature.")


def compute_sha256(content: bytes) -> str:
    """Compute SHA-256 hex digest of raw document bytes."""
    return hashlib.sha256(content).hexdigest()


def _save_upload_bytes(upload_dir: Path, user_id: UUID, document_id: UUID, content: bytes) -> Path:
    """Persist uploaded PDF under an isolated UUID path to avoid path traversal."""
    target_dir = upload_dir / str(user_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{document_id}.pdf"
    target_path.write_bytes(content)
    return target_path


def _sanitize_error_message(exc: Exception) -> str:
    """Produce a safe, bounded error description free of secrets or stack traces."""
    message = str(exc).strip() or exc.__class__.__name__
    return message[:300]


def _process_document_record(
    db: Session,
    doc: Document,
    content: bytes,
    settings: Settings,
    embedding_provider: EmbeddingProvider | None = None,
) -> int:
    """Run storage, extraction, chunking, embedding, and atomic DB persistence for a Document."""
    started = time.perf_counter()
    try:
        storage_path = _save_upload_bytes(settings.upload_dir, doc.user_id, doc.id, content)
        doc.storage_path = str(storage_path)
        doc.status = "processing"
        db.commit()

        extracted = extract_pdf(content)
        if not extracted.pages:
            raise BadRequestError("Uploaded PDF contains no extractable text.")

        chunks = chunk_pages(
            extracted.pages,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
        if not chunks:
            raise BadRequestError("No text chunks could be generated from the PDF.")

        provider = embedding_provider or get_embedding_provider(settings)
        contextual_texts = [
            (
                f"[Document: {doc.filename} | Page {c.page_number}]\n{c.content}"
                if settings.contextual_retrieval_enabled
                else c.content
            )
            for c in chunks
        ]
        vectors = provider.embed_texts(contextual_texts)

        # Replace any stale chunks and persist all new chunks atomically.
        db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
        chunk_rows = [
            DocumentChunk(
                document_id=doc.id,
                user_id=doc.user_id,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                content=chunk.content,
                parent_content=chunk.parent_content or chunk.content,
                contextual_content=ctx_text,
                bboxes_json=chunk.bboxes,
                embedding=vector,
            )
            for chunk, ctx_text, vector in zip(chunks, contextual_texts, vectors, strict=True)
        ]
        db.add_all(chunk_rows)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        doc.status = "completed"
        doc.error_message = None
        doc.ingestion_duration_ms = round(elapsed_ms, 2)
        doc.processed_at = utc_now()
        db.commit()
        db.refresh(doc)
        logger.info(
            "Ingestion completed document_id=%s chunks=%d duration_ms=%.2f",
            doc.id,
            len(chunk_rows),
            elapsed_ms,
        )
        return len(chunk_rows)

    except Exception as exc:
        db.rollback()
        db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
        failed_doc = db.get(Document, doc.id)
        if failed_doc is not None:
            failed_doc.status = "failed"
            failed_doc.error_message = _sanitize_error_message(exc)
            failed_doc.ingestion_duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            db.commit()
            db.refresh(failed_doc)
        logger.warning("Ingestion failed document_id=%s error=%s", doc.id, _sanitize_error_message(exc))
        raise


def create_upload_record(
    db: Session,
    user: User,
    filename: str,
    content: bytes,
    settings: Settings,
) -> tuple[Document, bool, int]:
    """Validate PDF, deduplicate by SHA-256, and persist initial Document record."""
    validate_pdf_upload(filename, content, settings.max_upload_size_bytes)
    file_hash = compute_sha256(content)
    safe_filename = Path(filename).name[:512]

    existing = db.scalar(
        select(Document).where(
            Document.user_id == user.id,
            Document.file_hash == file_hash,
            Document.status == "completed",
        )
    )
    if existing is not None:
        chunk_count = (
            db.scalar(select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == existing.id))
            or 0
        )
        logger.info("Duplicate upload skipped re-embedding document_id=%s", existing.id)
        return existing, True, int(chunk_count)

    doc = Document(
        user_id=user.id,
        filename=safe_filename,
        file_hash=file_hash,
        status="uploaded",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    storage_path = _save_upload_bytes(settings.upload_dir, user.id, doc.id, content)
    doc.storage_path = str(storage_path)
    db.commit()
    db.refresh(doc)
    return doc, False, 0


def process_document_background(document_id: UUID, content: bytes, settings: Settings) -> None:
    """Background worker entrypoint executing ingestion with an isolated database session."""
    from app.db.database import get_session_factory

    SessionLocal = get_session_factory(settings)
    with SessionLocal() as db:
        doc = db.get(Document, document_id)
        if doc is None:
            return
        try:
            _process_document_record(db=db, doc=doc, content=content, settings=settings)
        except Exception:
            # Failure status and sanitized error_message are already persisted on the Document row.
            return


def ingest_document(
    db: Session,
    user: User,
    filename: str,
    content: bytes,
    settings: Settings,
    embedding_provider: EmbeddingProvider | None = None,
) -> tuple[Document, bool, int]:
    """Validate, store, extract, chunk, embed, and persist a PDF document synchronously."""
    doc, duplicate, chunk_count = create_upload_record(db, user, filename, content, settings)
    if duplicate:
        return doc, True, chunk_count
    created_chunks = _process_document_record(
        db=db,
        doc=doc,
        content=content,
        settings=settings,
        embedding_provider=embedding_provider,
    )
    return doc, False, created_chunks
