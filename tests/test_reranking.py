"""Tests for cross-encoder / lexical reranking and separate score tracking."""

from uuid import uuid4

from app.services.reranking import LexicalCrossReranker
from app.services.retrieval import RetrievedChunk


def test_reranker_reorders_and_preserves_retrieval_scores() -> None:
    doc_id = uuid4()
    low_rel = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        filename="manual.pdf",
        page_number=1,
        chunk_index=0,
        content="The cafeteria serves lunch between noon and two o clock.",
        vector_score=0.55,
        keyword_score=0.40,
        rrf_score=0.032,
    )
    high_rel = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        filename="manual.pdf",
        page_number=2,
        chunk_index=1,
        content="The Recovery Point Objective (RPO) for PostgreSQL backups is 5 minutes.",
        vector_score=0.50,
        keyword_score=0.35,
        rrf_score=0.025,
    )

    reranker = LexicalCrossReranker()
    reranked = reranker.rerank(
        question="What is the Recovery Point Objective for PostgreSQL backups?",
        candidates=[low_rel, high_rel],
        top_k=2,
    )

    assert reranked[0].chunk_id == high_rel.chunk_id
    assert reranked[0].rerank_score is not None
    assert reranked[0].rerank_score > (reranked[1].rerank_score or 0.0)
    # Original retrieval scores remain intact
    assert reranked[0].rrf_score == 0.025
    assert reranked[0].vector_score == 0.50
    assert reranked[0].keyword_score == 0.35
