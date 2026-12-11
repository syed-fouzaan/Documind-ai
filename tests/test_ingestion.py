"""Unit and integration tests for extraction, cleaning, chunking, embeddings, and ingestion."""

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import BadRequestError, ExternalProviderError
from app.core.security import hash_password
from app.db.models import Document, DocumentChunk, User
from app.services.chunking import chunk_pages
from app.services.embeddings import (
    EmbeddingProvider,
    LocalHashEmbeddingProvider,
    validate_embedding_dimensions,
)
from app.services.extraction import clean_text, extract_pdf
from app.services.ingestion import ingest_document
from tests.conftest import make_pdf_bytes


def test_clean_text_and_pdf_extraction_preserves_pages() -> None:
    raw = "First line hyphen-\nated word.\r\n\r\n\r\nSecond   paragraph\x00 here."
    cleaned = clean_text(raw)
    assert "hyphenated" in cleaned
    assert "\x00" not in cleaned
    assert "\n\n" in cleaned

    pdf_bytes = make_pdf_bytes(["Alpha page one content.", "Beta page two content."])
    extracted = extract_pdf(pdf_bytes)
    assert extracted.total_pages == 2
    assert [p.page_number for p in extracted.pages] == [1, 2]
    assert "Alpha" in extracted.pages[0].text
    assert "Beta" in extracted.pages[1].text


def test_chunk_pages_respects_size_and_page_metadata() -> None:
    pdf_bytes = make_pdf_bytes(
        [
            " ".join(f"word{i}" for i in range(250)),
            " ".join(f"item{i}" for i in range(250)),
        ]
    )
    extracted = extract_pdf(pdf_bytes)

    chunks_256 = chunk_pages(extracted.pages, chunk_size=256, overlap=50)
    chunks_512 = chunk_pages(extracted.pages, chunk_size=512, overlap=50)

    assert len(chunks_256) > len(chunks_512)
    assert all(c.token_count <= 256 for c in chunks_256)
    assert [c.chunk_index for c in chunks_256] == list(range(len(chunks_256)))
    assert any(c.page_number == 1 for c in chunks_256)
    assert any(c.page_number == 2 for c in chunks_256)


def test_embedding_dimension_validation() -> None:
    provider = LocalHashEmbeddingProvider(dimension=384)
    vectors = provider.embed_texts(["hello world", "documind rag"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 384

    with pytest.raises(ExternalProviderError):
        validate_embedding_dimensions([[0.1, 0.2]], expected_dim=384)


class FailingEmbeddingProvider(EmbeddingProvider):
    dimension = 384

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise ExternalProviderError("Simulated upstream embedding outage")


def test_failed_ingestion_marks_failed_and_leaves_no_partial_chunks(
    db_session: Session,
    test_settings: Settings,
) -> None:
    user = User(email="fail@example.com", password_hash=hash_password("Pass1234!"))
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    pdf_bytes = make_pdf_bytes(["Valid page text that will fail during embedding."])
    with pytest.raises(ExternalProviderError):
        ingest_document(
            db=db_session,
            user=user,
            filename="broken.pdf",
            content=pdf_bytes,
            settings=test_settings,
            embedding_provider=FailingEmbeddingProvider(),
        )

    doc = db_session.scalar(select(Document).where(Document.user_id == user.id))
    assert doc is not None
    assert doc.status == "failed"
    assert doc.error_message is not None
    chunks = list(db_session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc.id)).all())
    assert chunks == []

    # Blank PDF (valid header, zero text) also marks failed cleanly
    blank_pdf = make_pdf_bytes(["   "])
    with pytest.raises(BadRequestError):
        ingest_document(
            db=db_session,
            user=user,
            filename="blank.pdf",
            content=blank_pdf,
            settings=test_settings,
        )


def test_gemini_embedding_provider_parses_batch_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from app.services.embeddings import GeminiEmbeddingProvider, get_embedding_provider

    captured: dict[str, object] = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"embeddings": [{"values": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}]}

    def fake_post(self, url: str, headers: dict, json: dict) -> FakeResponse:
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    cfg = Settings(
        embedding_provider="gemini",
        gemini_api_key="test-gemini-key",
        embedding_model="gemini-embedding-001",
        embedding_dimension=8,
    )
    provider = get_embedding_provider(cfg)
    assert isinstance(provider, GeminiEmbeddingProvider)

    vectors = provider.embed_texts(["hello gemini"])
    assert len(vectors) == 1
    assert len(vectors[0]) == 8
    assert captured["headers"] == {"x-goog-api-key": "test-gemini-key", "Content-Type": "application/json"}
    assert "batchEmbedContents" in str(captured["url"])
