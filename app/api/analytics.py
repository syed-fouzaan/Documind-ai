"""Observability and latency analytics endpoint for the in-app Grafana-style dashboard."""

import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.config import Settings, get_settings
from app.core.telemetry import http_telemetry
from app.db.database import get_db
from app.db.models import Document, DocumentChunk, QueryLog, User
from app.schemas.analytics import (
    AnalyticsOverviewResponse,
    CorpusStats,
    EndpointStat,
    EvaluationBenchmarkRow,
    LatencySummary,
    OptimizationInsight,
    PipelineStepStat,
    QueryTracePoint,
)
from app.services.cache import embedding_cache

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a pre-sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(sorted_values[low], 2)
    weight = rank - low
    return round(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight, 2)


def _estimate_query_cost_usd(log: QueryLog) -> float:
    """Estimate USD inference cost from stored token counts and model identifier."""
    model = (log.model_identifier or "").lower()
    if not model or "local" in model:
        return 0.0
    prompt_toks = int(log.prompt_tokens or 0)
    comp_toks = int(log.completion_tokens or 0)
    # Approximate published per-1M token pricing for flash-lite / mini tiers.
    if "pro" in model:
        in_rate, out_rate = 1.25, 5.00
    elif "flash-lite" in model or "mini" in model:
        in_rate, out_rate = 0.075, 0.30
    else:
        in_rate, out_rate = 0.15, 0.60
    return ((prompt_toks * in_rate) + (comp_toks * out_rate)) / 1_000_000.0


def _load_evaluation_benchmarks() -> list[EvaluationBenchmarkRow]:
    """Load persisted Experiment A-D results if generated."""
    results_path = (
        Path(__file__).resolve().parent.parent.parent / "evaluation" / "results" / "experiment_results.json"
    )
    if not results_path.exists():
        return []
    try:
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        rows = payload.get("results", [])
        return [EvaluationBenchmarkRow.model_validate(r) for r in rows]
    except Exception:
        return []


def _extract_step_timings(log: QueryLog) -> dict[str, float]:
    """Extract normalized step timings, synthesizing legacy buckets if pre-0003 rows exist."""
    raw = log.stage_timings_json or {}
    if raw:
        return {
            "embed_query_ms": float(raw.get("embed_query_ms", 0.0)),
            "vector_search_ms": float(raw.get("vector_search_ms", 0.0)),
            "keyword_search_ms": float(raw.get("keyword_search_ms", 0.0)),
            "fusion_ms": float(raw.get("fusion_ms", 0.0)),
            "reranking_ms": float(raw.get("reranking_ms", log.reranking_latency_ms)),
            "generation_ms": float(raw.get("generation_ms", log.generation_latency_ms)),
            "citation_db_ms": float(raw.get("citation_db_ms", 0.0)),
        }

    # Backward-compatible split for query logs created before step-level instrumentation.
    ret = float(log.retrieval_latency_ms or 0.0)
    rerank = float(log.reranking_latency_ms or 0.0)
    gen = float(log.generation_latency_ms or 0.0)
    overhead = max(0.0, round(float(log.total_latency_ms or 0.0) - (ret + rerank + gen), 2))
    return {
        "embed_query_ms": round(ret * 0.4, 2),
        "vector_search_ms": round(ret * 0.35, 2),
        "keyword_search_ms": round(ret * 0.2, 2),
        "fusion_ms": round(ret * 0.05, 2),
        "reranking_ms": rerank,
        "generation_ms": gen,
        "citation_db_ms": overhead,
    }


def _build_insights(
    summary: LatencySummary,
    steps: list[PipelineStepStat],
    corpus: CorpusStats,
    settings: Settings,
) -> list[OptimizationInsight]:
    """Generate actionable optimization recommendations from measured telemetry."""
    if summary.total_queries == 0:
        return [
            OptimizationInsight(
                severity="info",
                title="Run queries to profile bottlenecks",
                detail="Execute a few questions in the Workspace tab to capture real per-step latency waterfalls across embedding, pgvector, BM25, reranking, and LLM generation.",
                estimated_impact="Baseline required",
            )
        ]

    insights: list[OptimizationInsight] = []
    step_map = {s.step_key: s for s in steps}

    gen = step_map.get("generation_ms")
    if gen and gen.share_pct >= 55.0:
        insights.append(
            OptimizationInsight(
                severity="warning",
                title=f"LLM generation dominates ({gen.share_pct:.1f}% of request time)",
                detail=(
                    f"Average LLM response time is {gen.avg_ms:.0f} ms (p95 {gen.p95_ms:.0f} ms). "
                    "Use SSE streaming (/query/stream) for <400 ms perceived first-token latency, or trim MAX_CONTEXT_TOKENS / RERANKER_OUTPUT_K to reduce prompt tokens."
                ),
                estimated_impact="30-50% faster perceived latency",
            )
        )

    emb = step_map.get("embed_query_ms")
    if emb and emb.avg_ms >= 80.0:
        insights.append(
            OptimizationInsight(
                severity="warning",
                title=f"External query embedding call adds {emb.avg_ms:.0f} ms per query",
                detail="Each query calls the embedding API sequentially before pgvector search. Adding a Redis query-embedding TTL cache eliminates this network hop on repeated or similar questions.",
                estimated_impact=f"-{emb.avg_ms:.0f} ms on cache hits",
            )
        )

    kw = step_map.get("keyword_search_ms")
    if settings.keyword_backend == "bm25" and (corpus.total_chunks >= 500 or (kw and kw.avg_ms >= 40.0)):
        insights.append(
            OptimizationInsight(
                severity="warning",
                title="In-memory Python BM25 will bottleneck at higher chunk counts",
                detail=f"You currently have {corpus.total_chunks} indexed chunks. Switching KEYWORD_BACKEND=postgres_fts pushes lexical search directly into PostgreSQL's GIN index instead of loading chunks into Python.",
                estimated_impact="Constant-memory scaling under high load",
            )
        )

    if summary.p95_ms > 2000.0:
        insights.append(
            OptimizationInsight(
                severity="critical",
                title=f"p95 latency ({summary.p95_ms:.0f} ms) limits single-worker concurrency",
                detail="Because each sync FastAPI/Uvicorn worker blocks during external API HTTP calls, high RPM spikes will queue unless you run multiple async workers or offload ingestion with background workers.",
                estimated_impact="Higher sustainable RPM",
            )
        )

    if not insights:
        insights.append(
            OptimizationInsight(
                severity="ok",
                title="Pipeline latency is well-balanced",
                detail=f"p95 latency is {summary.p95_ms:.1f} ms across {summary.total_queries} queries. Use the Capacity Simulator below to model concurrency saturation as RPM grows.",
                estimated_impact="Healthy baseline",
            )
        )
    return insights


@router.get("/overview", response_model=AnalyticsOverviewResponse)
def get_analytics_overview(
    window_minutes: int = Query(default=1440, ge=0, le=43200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AnalyticsOverviewResponse:
    """Return Grafana-style latency percentiles, step waterfalls, HTTP stats, and insights."""
    stmt = select(QueryLog).where(QueryLog.user_id == current_user.id)
    if window_minutes > 0:
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=window_minutes)
        stmt = stmt.where(QueryLog.created_at >= cutoff)
    logs = list(db.scalars(stmt.order_by(QueryLog.created_at.desc()).limit(200)).all())

    totals = sorted(float(log.total_latency_ms or 0.0) for log in logs)
    total_count = len(logs)
    answered_count = sum(1 for log in logs if log.status == "answered")
    refused_count = sum(1 for log in logs if log.status == "insufficient_context")
    error_count = sum(1 for log in logs if log.error_status or log.status == "error")
    total_tokens = sum(int(log.total_tokens or 0) for log in logs)
    total_cost_usd = round(sum(_estimate_query_cost_usd(log) for log in logs), 6)

    # Calculate observed RPM over active window span (at least 1 minute to avoid division spikes).
    if total_count >= 2:
        newest = logs[0].created_at
        oldest = logs[-1].created_at
        span_minutes = max(1.0, (newest - oldest).total_seconds() / 60.0)
        qpm = round(total_count / span_minutes, 2)
    else:
        qpm = float(total_count)

    summary = LatencySummary(
        total_queries=total_count,
        answered_queries=answered_count,
        refused_queries=refused_count,
        error_queries=error_count,
        avg_ms=round(sum(totals) / total_count, 2) if total_count else 0.0,
        p50_ms=_percentile(totals, 50),
        p95_ms=_percentile(totals, 95),
        p99_ms=_percentile(totals, 99),
        total_tokens=total_tokens,
        avg_tokens_per_query=round(total_tokens / total_count, 1) if total_count else 0.0,
        estimated_cost_usd=total_cost_usd,
        queries_per_minute=qpm,
    )

    step_defs = [
        ("embed_query_ms", "Query Embedding", "external_api"),
        ("vector_search_ms", "Vector Search (pgvector)", "database"),
        ("keyword_search_ms", "Keyword Search (BM25/FTS)", "database"),
        ("fusion_ms", "RRF Fusion", "compute"),
        ("reranking_ms", "Cross Reranking", "compute"),
        ("generation_ms", "LLM Generation", "external_api"),
        ("citation_db_ms", "Citations & DB Log", "overhead"),
    ]

    extracted_list = [_extract_step_timings(log) for log in logs]
    avg_sum = 0.0
    step_avgs: dict[str, float] = {}
    step_p95s: dict[str, float] = {}
    for key, _, _ in step_defs:
        vals = sorted(item[key] for item in extracted_list)
        avg_val = round(sum(vals) / len(vals), 2) if vals else 0.0
        step_avgs[key] = avg_val
        step_p95s[key] = _percentile(vals, 95)
        avg_sum += avg_val

    steps = [
        PipelineStepStat(
            step_key=key,
            label=label,
            avg_ms=step_avgs[key],
            p95_ms=step_p95s[key],
            share_pct=round((step_avgs[key] / avg_sum) * 100.0, 1) if avg_sum > 0 else 0.0,
            category=category,
        )
        for key, label, category in step_defs
    ]

    traces = [
        QueryTracePoint(
            query_id=log.id,
            request_id=log.request_id,
            question=log.question,
            status=log.status,
            model_identifier=log.model_identifier,
            total_tokens=int(log.total_tokens or 0),
            total_latency_ms=round(float(log.total_latency_ms or 0.0), 2),
            embed_query_ms=timings["embed_query_ms"],
            vector_search_ms=timings["vector_search_ms"],
            keyword_search_ms=timings["keyword_search_ms"],
            fusion_ms=timings["fusion_ms"],
            reranking_ms=timings["reranking_ms"],
            generation_ms=timings["generation_ms"],
            citation_db_ms=timings["citation_db_ms"],
            created_at=log.created_at,
        )
        for log, timings in zip(logs[:40], extracted_list[:40], strict=True)
    ]

    # HTTP route latency breakdown from in-memory ring buffer.
    grouped_http: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for sample in http_telemetry.snapshot():
        if sample.path.startswith("/api/"):
            grouped_http[(sample.method, sample.path)].append((sample.status_code, sample.duration_ms))

    endpoints: list[EndpointStat] = []
    for (method, path), items in sorted(grouped_http.items()):
        durations = sorted(d for _, d in items)
        err_cnt = sum(1 for code, _ in items if code >= 400)
        endpoints.append(
            EndpointStat(
                method=method,
                path=path,
                count=len(items),
                error_count=err_cnt,
                avg_ms=round(sum(durations) / len(durations), 2),
                p95_ms=_percentile(durations, 95),
                max_ms=round(max(durations), 2),
            )
        )
    endpoints.sort(key=lambda e: e.p95_ms, reverse=True)

    # Corpus & ingestion stats.
    user_docs = list(db.scalars(select(Document).where(Document.user_id == current_user.id)).all())
    total_chunks = (
        db.scalar(select(func.count(DocumentChunk.id)).where(DocumentChunk.user_id == current_user.id)) or 0
    )
    ingest_durations = [
        float(d.ingestion_duration_ms) for d in user_docs if d.ingestion_duration_ms is not None
    ]
    corpus = CorpusStats(
        total_documents=len(user_docs),
        completed_documents=sum(1 for d in user_docs if d.status == "completed"),
        failed_documents=sum(1 for d in user_docs if d.status == "failed"),
        processing_documents=sum(1 for d in user_docs if d.status in ("uploaded", "processing")),
        total_chunks=int(total_chunks),
        avg_ingestion_ms=round(sum(ingest_durations) / len(ingest_durations), 2) if ingest_durations else 0.0,
    )

    insights = _build_insights(summary, steps, corpus, settings)

    return AnalyticsOverviewResponse(
        window_minutes=window_minutes,
        active_config={
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "embedding_provider": settings.embedding_provider,
            "embedding_dimension": settings.embedding_dimension,
            "keyword_backend": settings.keyword_backend,
            "reranker_enabled": settings.reranker_enabled,
            "reranker_provider": settings.reranker_provider,
            "chunk_size": settings.chunk_size,
            "embedding_cache_enabled": settings.embedding_cache_enabled,
        },
        cache_stats=embedding_cache.stats(),
        summary=summary,
        steps=steps,
        traces=traces,
        endpoints=endpoints,
        corpus=corpus,
        insights=insights,
        evaluation_benchmarks=_load_evaluation_benchmarks(),
    )
