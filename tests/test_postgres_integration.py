"""PostgreSQL + pgvector integration test executed in CI when TEST_POSTGRES_URL is set."""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings, get_settings
from app.db.database import create_db_engine, get_db
from app.main import create_app
from app.services.embeddings import LocalHashEmbeddingProvider
from app.services.retrieval import keyword_search_postgres_fts, vector_search
from tests.conftest import make_pdf_bytes, register_and_login

POSTGRES_URL = os.getenv("TEST_POSTGRES_URL", "")


@pytest.mark.skipif(not POSTGRES_URL, reason="TEST_POSTGRES_URL not configured")
def test_postgres_pgvector_fts_end_to_end(tmp_path: Path) -> None:
    """Verify full RAG pipeline against live PostgreSQL + pgvector + GIN FTS."""
    pg_settings = Settings(
        app_env="test",
        secret_key="ci-test-secret-key-at-least-32-characters",
        database_url=POSTGRES_URL,
        upload_dir=tmp_path / "uploads",
        embedding_provider="local_hash",
        embedding_dimension=384,
        llm_provider="local_extractive",
        reranker_provider="lexical",
        reranker_enabled=True,
    )
    engine = create_db_engine(POSTGRES_URL)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    # Confirm pgvector extension and indexes exist from Alembic migration
    with engine.connect() as conn:
        ext = conn.execute(text("SELECT extname FROM pg_extension WHERE extname = 'vector'")).scalar()
        assert ext == "vector"

    app = create_app()

    def override_get_db():
        with SessionLocal() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: pg_settings

    with TestClient(app) as client:
        headers = register_and_login(client, "pgtest@example.com")
        pdf_bytes = make_pdf_bytes(
            [
                "PostgreSQL PITR continuously ships WAL logs achieving a 5 minute RPO.",
                "AcmeCorp policy SEC-2026 enforces Argon2id password hashing.",
            ]
        )
        up = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files={"file": ("pg_manual.pdf", pdf_bytes, "application/pdf")},
        )
        assert up.status_code == 201, up.text
        doc_id = up.json()["document_id"]

        res = client.post(
            "/api/v1/query",
            headers=headers,
            json={"question": "What RPO does PostgreSQL PITR achieve?", "document_ids": [doc_id]},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["status"] == "answered"
        assert len(body["citations"]) >= 1

        # Verify native pgvector cosine search and PostgreSQL GIN FTS directly
        me = client.get("/api/v1/auth/me", headers=headers).json()
        from uuid import UUID

        user_uuid = UUID(me["id"])
        emb = LocalHashEmbeddingProvider(dimension=384)
        with SessionLocal() as session:
            vec_hits = vector_search(session, user_uuid, emb.embed_query("SEC-2026 Argon2id"), top_k=5)
            fts_hits = keyword_search_postgres_fts(session, user_uuid, "SEC-2026 Argon2id", top_k=5)
            assert len(vec_hits) >= 1
            assert len(fts_hits) >= 1

    engine.dispose()
