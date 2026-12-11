"""Hybrid retrieval combining vector similarity and keyword/BM25 search."""

import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from uuid import UUID

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """Candidate chunk with separated retrieval and reranking scores."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    page_number: int
    chunk_index: int
    content: str
    parent_content: str = ""
    contextual_content: str = ""
    bboxes: list[dict[str, float]] = field(default_factory=list)
    vector_score: float | None = None
    keyword_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None

    def with_scores(self, **kwargs: float | None) -> "RetrievedChunk":
        """Return a copy with updated score fields."""
        return replace(self, **kwargs)


def _tokenize_lexical(text: str) -> list[str]:
    """Tokenize text into normalized lowercase alphanumeric terms for BM25."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D numpy arrays."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _load_scoped_chunks(
    db: Session,
    user_id: UUID,
    document_ids: list[UUID] | None = None,
) -> list[tuple[DocumentChunk, str]]:
    """Fetch completed chunks strictly scoped to the authenticated user."""
    stmt = (
        select(DocumentChunk, Document.filename)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(
            DocumentChunk.user_id == user_id,
            Document.user_id == user_id,
            Document.status == "completed",
        )
    )
    if document_ids:
        stmt = stmt.where(Document.id.in_(document_ids))
    return list(db.execute(stmt).all())


def _to_retrieved_chunk(
    chunk: DocumentChunk,
    filename: str,
    vector_score: float | None = None,
    keyword_score: float | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        filename=filename,
        page_number=chunk.page_number,
        chunk_index=chunk.chunk_index,
        content=chunk.content,
        parent_content=chunk.parent_content or chunk.content,
        contextual_content=chunk.contextual_content or chunk.content,
        bboxes=list(chunk.bboxes_json or []),
        vector_score=vector_score,
        keyword_score=keyword_score,
    )


def vector_search(
    db: Session,
    user_id: UUID,
    query_embedding: list[float],
    top_k: int = 20,
    document_ids: list[UUID] | None = None,
) -> list[RetrievedChunk]:
    """Retrieve top-K semantically similar chunks using pgvector or numpy cosine fallback."""
    if document_ids is not None and len(document_ids) == 0:
        return []

    dialect_name = db.bind.dialect.name if db.bind is not None else "sqlite"
    if dialect_name == "postgresql":
        distance_expr = DocumentChunk.embedding.cosine_distance(query_embedding)
        stmt = (
            select(DocumentChunk, Document.filename, distance_expr.label("distance"))
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                DocumentChunk.user_id == user_id,
                Document.user_id == user_id,
                Document.status == "completed",
            )
        )
        if document_ids:
            stmt = stmt.where(Document.id.in_(document_ids))
        stmt = stmt.order_by(distance_expr.asc()).limit(top_k)

        rows = db.execute(stmt).all()
        return [
            _to_retrieved_chunk(chunk, filename, vector_score=round(1.0 - float(distance), 6))
            for chunk, filename, distance in rows
        ]

    # Dialect fallback (e.g., SQLite in local unit tests)
    rows = _load_scoped_chunks(db, user_id, document_ids)
    if not rows:
        return []

    q_vec = np.asarray(query_embedding, dtype=np.float32)
    scored: list[RetrievedChunk] = []
    for chunk, filename in rows:
        c_vec = np.asarray(chunk.embedding, dtype=np.float32)
        score = _cosine_similarity(q_vec, c_vec)
        scored.append(_to_retrieved_chunk(chunk, filename, vector_score=round(score, 6)))
    scored.sort(key=lambda item: item.vector_score or 0.0, reverse=True)
    return scored[:top_k]


def keyword_search_bm25(
    db: Session,
    user_id: UUID,
    question: str,
    top_k: int = 20,
    document_ids: list[UUID] | None = None,
) -> list[RetrievedChunk]:
    """Perform strict Okapi BM25 lexical search over the user's scoped chunks."""
    if document_ids is not None and len(document_ids) == 0:
        return []

    query_tokens = _tokenize_lexical(question)
    if not query_tokens:
        return []

    rows = _load_scoped_chunks(db, user_id, document_ids)
    if not rows:
        return []

    tokenized_corpus = [_tokenize_lexical(chunk.contextual_content or chunk.content) for chunk, _ in rows]
    non_empty_indices = [idx for idx, toks in enumerate(tokenized_corpus) if toks]
    if not non_empty_indices:
        return []

    filtered_corpus = [tokenized_corpus[i] for i in non_empty_indices]
    num_docs = len(filtered_corpus)
    avgdl = sum(len(doc) for doc in filtered_corpus) / num_docs
    k1 = 1.5
    b = 0.75

    doc_freqs: Counter[str] = Counter()
    term_freqs: list[Counter[str]] = []
    for tokens in filtered_corpus:
        tf = Counter(tokens)
        term_freqs.append(tf)
        doc_freqs.update(tf.keys())

    unique_q_terms = list(dict.fromkeys(query_tokens))
    scored: list[RetrievedChunk] = []
    for corpus_pos, tokens in enumerate(filtered_corpus):
        tf = term_freqs[corpus_pos]
        dl = len(tokens)
        score = 0.0
        for term in unique_q_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = doc_freqs[term]
            # Lucene-style smoothed BM25 IDF avoids zero/negative weights on small corpora (N <= 2).
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((freq * (k1 + 1.0)) / denom)

        if score <= 0.0:
            continue
        chunk, filename = rows[non_empty_indices[corpus_pos]]
        scored.append(_to_retrieved_chunk(chunk, filename, keyword_score=round(float(score), 6)))

    scored.sort(key=lambda item: item.keyword_score or 0.0, reverse=True)
    return scored[:top_k]


def keyword_search_postgres_fts(
    db: Session,
    user_id: UUID,
    question: str,
    top_k: int = 20,
    document_ids: list[UUID] | None = None,
) -> list[RetrievedChunk]:
    """Perform PostgreSQL Full-Text Search using GIN-indexed tsvector and ts_rank_cd."""
    if document_ids is not None and len(document_ids) == 0:
        return []

    dialect_name = db.bind.dialect.name if db.bind is not None else "sqlite"
    if dialect_name != "postgresql":
        return keyword_search_bm25(db, user_id, question, top_k=top_k, document_ids=document_ids)

    ts_vector = func.to_tsvector("english", DocumentChunk.content)
    ts_query = func.websearch_to_tsquery("english", question)
    rank_expr = func.ts_rank_cd(ts_vector, ts_query)

    stmt = (
        select(DocumentChunk, Document.filename, rank_expr.label("rank"))
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(
            DocumentChunk.user_id == user_id,
            Document.user_id == user_id,
            Document.status == "completed",
            ts_vector.op("@@")(ts_query),
        )
    )
    if document_ids:
        stmt = stmt.where(Document.id.in_(document_ids))
    stmt = stmt.order_by(rank_expr.desc()).limit(top_k)

    rows = db.execute(stmt).all()
    if not rows:
        return keyword_search_bm25(db, user_id, question, top_k=top_k, document_ids=document_ids)

    return [
        _to_retrieved_chunk(chunk, filename, keyword_score=round(float(rank), 6))
        for chunk, filename, rank in rows
    ]
