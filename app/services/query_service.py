"""End-to-end async/sync RAG query service with embedding cache, SSE streaming, and logging."""

import json
import time
from collections.abc import AsyncIterator
from uuid import UUID

import anyio
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ResourceNotFoundError
from app.core.logging import request_id_ctx
from app.db.models import Document, QueryLog, User
from app.schemas.query import QueryResponse, RetrievalScoreDebug
from app.services.cache import embedding_cache, make_embedding_cache_key
from app.services.citations import validate_citations
from app.services.embeddings import EmbeddingProvider, get_embedding_provider
from app.services.fusion import reciprocal_rank_fusion
from app.services.generation import (
    INSUFFICIENT_CONTEXT_ANSWER,
    GenerationOutput,
    LLMProvider,
    get_llm_provider,
)
from app.services.reranking import Reranker, get_reranker
from app.services.retrieval import (
    RetrievedChunk,
    keyword_search_bm25,
    keyword_search_postgres_fts,
    vector_search,
)


def _validate_requested_documents(
    db: Session,
    user_id: UUID,
    document_ids: list[UUID] | None,
) -> list[UUID] | None:
    """Verify all explicitly requested document IDs exist and belong to the current user."""
    if document_ids is None:
        return None
    if len(document_ids) == 0:
        return []

    unique_ids = list(dict.fromkeys(document_ids))
    owned_ids = set(
        db.scalars(
            select(Document.id).where(
                Document.user_id == user_id,
                Document.id.in_(unique_ids),
            )
        ).all()
    )
    if len(owned_ids) != len(unique_ids):
        raise ResourceNotFoundError("One or more requested documents were not found.")
    return unique_ids


def _get_cached_or_compute_query_vec_sync(
    emb_provider: EmbeddingProvider,
    question: str,
    settings: Settings,
) -> list[float]:
    if settings.embedding_cache_enabled:
        key = make_embedding_cache_key(
            settings.embedding_provider,
            settings.embedding_model,
            settings.embedding_dimension,
            question,
        )
        cached = embedding_cache.get(key)
        if cached is not None:
            return cached
        vec = emb_provider.embed_query(question)
        embedding_cache.set(key, vec)
        return vec
    return emb_provider.embed_query(question)


async def _aget_cached_or_compute_query_vec(
    emb_provider: EmbeddingProvider,
    question: str,
    settings: Settings,
) -> list[float]:
    if settings.embedding_cache_enabled:
        key = make_embedding_cache_key(
            settings.embedding_provider,
            settings.embedding_model,
            settings.embedding_dimension,
            question,
        )
        cached = embedding_cache.get(key)
        if cached is not None:
            return cached
        vec = await emb_provider.aembed_query(question)
        embedding_cache.set(key, vec)
        return vec
    return await emb_provider.aembed_query(question)


def _search_and_fuse_from_vec(
    db: Session,
    user: User,
    question: str,
    query_vec: list[float],
    settings: Settings,
    scoped_doc_ids: list[UUID] | None,
    embed_query_ms: float,
    ret_start: float,
) -> tuple[list[RetrievedChunk], float, dict[str, float]]:
    t1 = time.perf_counter()
    vec_hits = vector_search(
        db=db,
        user_id=user.id,
        query_embedding=query_vec,
        top_k=settings.vector_top_k,
        document_ids=scoped_doc_ids,
    )
    vector_search_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    t2 = time.perf_counter()
    kw_fn = keyword_search_postgres_fts if settings.keyword_backend == "postgres_fts" else keyword_search_bm25
    kw_hits = kw_fn(
        db=db,
        user_id=user.id,
        question=question,
        top_k=settings.keyword_top_k,
        document_ids=scoped_doc_ids,
    )
    keyword_search_ms = round((time.perf_counter() - t2) * 1000.0, 2)

    t3 = time.perf_counter()
    fused_candidates = reciprocal_rank_fusion(
        vector_results=vec_hits,
        keyword_results=kw_hits,
        k=settings.rrf_k,
        limit=settings.reranker_input_k,
    )
    fusion_ms = round((time.perf_counter() - t3) * 1000.0, 2)

    retrieval_latency_ms = round((time.perf_counter() - ret_start) * 1000.0, 2)
    timings = {
        "embed_query_ms": embed_query_ms,
        "vector_search_ms": vector_search_ms,
        "keyword_search_ms": keyword_search_ms,
        "fusion_ms": fusion_ms,
    }
    return fused_candidates, retrieval_latency_ms, timings


def _apply_reranking(
    question: str,
    fused_candidates: list[RetrievedChunk],
    use_rerank: bool,
    settings: Settings,
    reranker: Reranker | None,
) -> tuple[list[RetrievedChunk], float]:
    """Optionally rerank fused candidates and measure reranking latency."""
    rerank_start = time.perf_counter()
    if use_rerank and fused_candidates:
        active_reranker = reranker or get_reranker(settings)
        final_chunks = active_reranker.rerank(
            question=question,
            candidates=fused_candidates,
            top_k=settings.reranker_output_k,
        )
    else:
        final_chunks = fused_candidates[: settings.reranker_output_k]
    reranking_latency_ms = round((time.perf_counter() - rerank_start) * 1000.0, 2)
    return final_chunks, reranking_latency_ms


def _record_failed_query_log(
    db: Session,
    user: User,
    question: str,
    final_chunks: list[RetrievedChunk],
    retrieval_latency_ms: float,
    reranking_latency_ms: float,
    step_timings: dict[str, float],
    total_start: float,
    exc: Exception,
) -> None:
    """Persist failed query attempt so errors are visible in Grafana telemetry."""
    total_latency_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
    try:
        db.add(
            QueryLog(
                request_id=request_id_ctx.get(),
                user_id=user.id,
                question=question,
                answer=f"Error: {exc.__class__.__name__}",
                status="error",
                citations_json=[],
                retrieved_chunk_ids=[str(c.chunk_id) for c in final_chunks],
                retrieval_latency_ms=retrieval_latency_ms,
                reranking_latency_ms=reranking_latency_ms,
                generation_latency_ms=0.0,
                total_latency_ms=total_latency_ms,
                stage_timings_json={**step_timings, "reranking_ms": reranking_latency_ms},
                error_status=exc.__class__.__name__,
            )
        )
        db.commit()
    except Exception:
        db.rollback()


def _finalize_and_log(
    db: Session,
    user: User,
    question: str,
    final_chunks: list[RetrievedChunk],
    gen_output: GenerationOutput,
    retrieval_latency_ms: float,
    reranking_latency_ms: float,
    generation_latency_ms: float,
    step_timings: dict[str, float],
    total_start: float,
) -> QueryResponse:
    """Validate citations, enforce refusal invariants, persist QueryLog, and build QueryResponse."""
    post_start = time.perf_counter()
    citations = validate_citations(gen_output.raw_citations, final_chunks)
    status_val = gen_output.status
    answer_text = gen_output.answer

    if status_val == "insufficient_context" or not citations:
        status_val = "insufficient_context"
        citations = []
        answer_text = INSUFFICIENT_CONTEXT_ANSWER

    total_latency_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
    citation_db_ms = round((time.perf_counter() - post_start) * 1000.0, 2)
    full_timings = {
        **step_timings,
        "reranking_ms": reranking_latency_ms,
        "generation_ms": generation_latency_ms,
        "citation_db_ms": citation_db_ms,
    }

    log_row = QueryLog(
        request_id=request_id_ctx.get(),
        user_id=user.id,
        question=question,
        answer=answer_text,
        status=status_val,
        citations_json=[c.model_dump(mode="json") for c in citations],
        retrieved_chunk_ids=[str(c.chunk_id) for c in final_chunks],
        model_identifier=gen_output.model_identifier or None,
        prompt_tokens=gen_output.prompt_tokens,
        completion_tokens=gen_output.completion_tokens,
        total_tokens=gen_output.total_tokens,
        retrieval_latency_ms=retrieval_latency_ms,
        reranking_latency_ms=reranking_latency_ms,
        generation_latency_ms=generation_latency_ms,
        total_latency_ms=total_latency_ms,
        stage_timings_json=full_timings,
        error_status=None,
    )
    db.add(log_row)
    db.commit()
    db.refresh(log_row)

    return QueryResponse(
        query_id=log_row.id,
        answer=answer_text,
        citations=citations,
        status=status_val,  # type: ignore[arg-type]
        retrieval_latency_ms=retrieval_latency_ms,
        reranking_latency_ms=reranking_latency_ms,
        generation_latency_ms=generation_latency_ms,
        total_latency_ms=total_latency_ms,
        stage_timings=full_timings,
        retrieval_details=[
            RetrievalScoreDebug(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                page_number=c.page_number,
                vector_score=c.vector_score,
                keyword_score=c.keyword_score,
                rrf_score=c.rrf_score,
                rerank_score=c.rerank_score,
            )
            for c in final_chunks
        ],
    )


def run_rag_query(
    db: Session,
    user: User,
    question: str,
    settings: Settings,
    document_ids: list[UUID] | None = None,
    rerank_override: bool | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    reranker: Reranker | None = None,
    llm_provider: LLMProvider | None = None,
) -> QueryResponse:
    """Execute synchronous RAG pipeline (used by evaluation runner and unit tests)."""
    total_start = time.perf_counter()
    scoped_doc_ids = _validate_requested_documents(db, user.id, document_ids)

    emb_provider = embedding_provider or get_embedding_provider(settings)
    gen_provider = llm_provider or get_llm_provider(settings)
    use_rerank = settings.reranker_enabled if rerank_override is None else rerank_override

    ret_start = time.perf_counter()
    t0 = time.perf_counter()
    query_vec = _get_cached_or_compute_query_vec_sync(emb_provider, question, settings)
    embed_query_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    fused_candidates, retrieval_latency_ms, step_timings = _search_and_fuse_from_vec(
        db=db,
        user=user,
        question=question,
        query_vec=query_vec,
        settings=settings,
        scoped_doc_ids=scoped_doc_ids,
        embed_query_ms=embed_query_ms,
        ret_start=ret_start,
    )
    final_chunks, reranking_latency_ms = _apply_reranking(
        question=question,
        fused_candidates=fused_candidates,
        use_rerank=use_rerank,
        settings=settings,
        reranker=reranker,
    )

    gen_start = time.perf_counter()
    try:
        gen_output = gen_provider.generate(
            question=question,
            chunks=final_chunks,
            max_context_tokens=settings.max_context_tokens,
        )
    except Exception as exc:
        _record_failed_query_log(
            db,
            user,
            question,
            final_chunks,
            retrieval_latency_ms,
            reranking_latency_ms,
            step_timings,
            total_start,
            exc,
        )
        raise

    generation_latency_ms = round((time.perf_counter() - gen_start) * 1000.0, 2)
    return _finalize_and_log(
        db=db,
        user=user,
        question=question,
        final_chunks=final_chunks,
        gen_output=gen_output,
        retrieval_latency_ms=retrieval_latency_ms,
        reranking_latency_ms=reranking_latency_ms,
        generation_latency_ms=generation_latency_ms,
        step_timings=step_timings,
        total_start=total_start,
    )


async def arun_rag_query(
    db: Session,
    user: User,
    question: str,
    settings: Settings,
    document_ids: list[UUID] | None = None,
    rerank_override: bool | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    reranker: Reranker | None = None,
    llm_provider: LLMProvider | None = None,
) -> QueryResponse:
    """Execute non-blocking async RAG pipeline for concurrent FastAPI endpoints."""
    total_start = time.perf_counter()
    scoped_doc_ids = await anyio.to_thread.run_sync(_validate_requested_documents, db, user.id, document_ids)

    emb_provider = embedding_provider or get_embedding_provider(settings)
    gen_provider = llm_provider or get_llm_provider(settings)
    use_rerank = settings.reranker_enabled if rerank_override is None else rerank_override

    ret_start = time.perf_counter()
    t0 = time.perf_counter()
    query_vec = await _aget_cached_or_compute_query_vec(emb_provider, question, settings)
    embed_query_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    fused_candidates, retrieval_latency_ms, step_timings = await anyio.to_thread.run_sync(
        _search_and_fuse_from_vec,
        db,
        user,
        question,
        query_vec,
        settings,
        scoped_doc_ids,
        embed_query_ms,
        ret_start,
    )
    final_chunks, reranking_latency_ms = await anyio.to_thread.run_sync(
        _apply_reranking,
        question,
        fused_candidates,
        use_rerank,
        settings,
        reranker,
    )

    gen_start = time.perf_counter()
    try:
        gen_output = await gen_provider.agenerate(
            question=question,
            chunks=final_chunks,
            max_context_tokens=settings.max_context_tokens,
        )
    except Exception as exc:
        await anyio.to_thread.run_sync(
            _record_failed_query_log,
            db,
            user,
            question,
            final_chunks,
            retrieval_latency_ms,
            reranking_latency_ms,
            step_timings,
            total_start,
            exc,
        )
        raise

    generation_latency_ms = round((time.perf_counter() - gen_start) * 1000.0, 2)
    return await anyio.to_thread.run_sync(
        _finalize_and_log,
        db,
        user,
        question,
        final_chunks,
        gen_output,
        retrieval_latency_ms,
        reranking_latency_ms,
        generation_latency_ms,
        step_timings,
        total_start,
    )


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def astream_rag_query(
    db: Session,
    user: User,
    question: str,
    settings: Settings,
    document_ids: list[UUID] | None = None,
    rerank_override: bool | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    reranker: Reranker | None = None,
    llm_provider: LLMProvider | None = None,
) -> AsyncIterator[str]:
    """Stream RAG pipeline stages, live upstream answer tokens, and verified QueryResponse as SSE."""
    total_start = time.perf_counter()
    scoped_doc_ids = await anyio.to_thread.run_sync(_validate_requested_documents, db, user.id, document_ids)

    emb_provider = embedding_provider or get_embedding_provider(settings)
    gen_provider = llm_provider or get_llm_provider(settings)
    use_rerank = settings.reranker_enabled if rerank_override is None else rerank_override

    final_chunks: list[RetrievedChunk] = []
    retrieval_latency_ms = 0.0
    reranking_latency_ms = 0.0
    step_timings: dict[str, float] = {}

    try:
        yield _sse_event("stage", {"stage": "retrieving"})
        ret_start = time.perf_counter()
        t0 = time.perf_counter()
        query_vec = await _aget_cached_or_compute_query_vec(emb_provider, question, settings)
        embed_query_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        fused_candidates, retrieval_latency_ms, step_timings = await anyio.to_thread.run_sync(
            _search_and_fuse_from_vec,
            db,
            user,
            question,
            query_vec,
            settings,
            scoped_doc_ids,
            embed_query_ms,
            ret_start,
        )

        yield _sse_event("stage", {"stage": "reranking"})
        final_chunks, reranking_latency_ms = await anyio.to_thread.run_sync(
            _apply_reranking,
            question,
            fused_candidates,
            use_rerank,
            settings,
            reranker,
        )

        yield _sse_event("stage", {"stage": "generating"})
        gen_start = time.perf_counter()
        gen_output: GenerationOutput | None = None

        async for kind, payload in gen_provider.astream_generate(
            question=question,
            chunks=final_chunks,
            max_context_tokens=settings.max_context_tokens,
        ):
            if kind == "delta" and isinstance(payload, str):
                yield _sse_event("token", {"delta": payload})
            elif kind == "output" and isinstance(payload, GenerationOutput):
                gen_output = payload

        if gen_output is None:
            gen_output = await gen_provider.agenerate(
                question=question,
                chunks=final_chunks,
                max_context_tokens=settings.max_context_tokens,
            )

        generation_latency_ms = round((time.perf_counter() - gen_start) * 1000.0, 2)
        response = await anyio.to_thread.run_sync(
            _finalize_and_log,
            db,
            user,
            question,
            final_chunks,
            gen_output,
            retrieval_latency_ms,
            reranking_latency_ms,
            generation_latency_ms,
            step_timings,
            total_start,
        )
        yield _sse_event("complete", response.model_dump(mode="json"))
    except Exception as exc:
        await anyio.to_thread.run_sync(
            _record_failed_query_log,
            db,
            user,
            question,
            final_chunks,
            retrieval_latency_ms,
            reranking_latency_ms,
            step_timings,
            total_start,
            exc,
        )
        yield _sse_event("error", {"message": str(exc) or "Query streaming failed."})
