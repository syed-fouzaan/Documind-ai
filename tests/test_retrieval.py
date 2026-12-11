"""Tests for vector search, BM25 keyword search, and Reciprocal Rank Fusion."""

from uuid import uuid4

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.security import hash_password
from app.db.models import User
from app.services.embeddings import LocalHashEmbeddingProvider
from app.services.fusion import reciprocal_rank_fusion
from app.services.ingestion import ingest_document
from app.services.retrieval import RetrievedChunk, keyword_search_bm25, vector_search
from tests.conftest import make_pdf_bytes


def test_rrf_fusion_combines_and_preserves_scores() -> None:
    c1, c2, c3 = uuid4(), uuid4(), uuid4()
    doc_id = uuid4()

    vec_hits = [
        RetrievedChunk(c1, doc_id, "a.pdf", 1, 0, "first", vector_score=0.92),
        RetrievedChunk(c2, doc_id, "a.pdf", 1, 1, "second", vector_score=0.81),
    ]
    kw_hits = [
        RetrievedChunk(c2, doc_id, "a.pdf", 1, 1, "second", keyword_score=5.4),
        RetrievedChunk(c3, doc_id, "a.pdf", 2, 2, "third", keyword_score=3.1),
    ]

    fused = reciprocal_rank_fusion(vec_hits, kw_hits, k=60, limit=10)
    # c2 appears in both lists (rank 2 + rank 1) so should outrank c1 (rank 1 only) and c3 (rank 2 only)
    assert fused[0].chunk_id == c2
    assert fused[0].vector_score == 0.81
    assert fused[0].keyword_score == 5.4
    assert fused[0].rrf_score > fused[1].rrf_score
    assert fused[0].rerank_score is None


def test_hybrid_retrieval_finds_exact_and_semantic_matches(
    db_session: Session,
    test_settings: Settings,
) -> None:
    user = User(email="ret@example.com", password_hash=hash_password("Pass1234!"))
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    emb = LocalHashEmbeddingProvider(dimension=384)
    pdf_bytes = make_pdf_bytes(
        [
            "Policy identifier SEC-2026 mandates Argon2id password hashing with 64 MiB memory.",
            "Annual employee vacation PTO allowance is 22 days with 5 carryover days.",
        ]
    )
    doc, _, _ = ingest_document(
        db_session, user, "policy.pdf", pdf_bytes, test_settings, embedding_provider=emb
    )

    q = "What does SEC-2026 mandate for password hashing?"
    kw = keyword_search_bm25(db_session, user.id, q, top_k=5, document_ids=[doc.id])
    vec = vector_search(db_session, user.id, emb.embed_query(q), top_k=5, document_ids=[doc.id])

    assert len(kw) >= 1
    assert "SEC-2026" in kw[0].content
    assert len(vec) >= 1
    assert "Argon2id" in vec[0].content


def test_pgvector_cosine_distance_compiles_for_postgresql() -> None:
    from sqlalchemy import select
    from sqlalchemy.dialects import postgresql

    from app.db.models import DocumentChunk

    dist = DocumentChunk.embedding.cosine_distance([0.1] * 384)
    stmt = select(DocumentChunk.id, dist.label("distance")).order_by(dist.asc())
    compiled = str(stmt.compile(dialect=postgresql.dialect()))
    assert "<=>" in compiled
