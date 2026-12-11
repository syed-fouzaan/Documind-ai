"""Analytics and Grafana-style observability response schemas."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class LatencySummary(BaseModel):
    """Aggregate latency percentiles and counts."""

    total_queries: int
    answered_queries: int
    refused_queries: int
    error_queries: int
    avg_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    total_tokens: int
    avg_tokens_per_query: float
    estimated_cost_usd: float
    queries_per_minute: float


class PipelineStepStat(BaseModel):
    """Aggregate timing statistics for one RAG pipeline step."""

    step_key: str
    label: str
    avg_ms: float
    p95_ms: float
    share_pct: float
    category: str


class QueryTracePoint(BaseModel):
    """Single request waterfall trace for time-series and Gantt inspection."""

    query_id: UUID
    request_id: str
    question: str
    status: str
    model_identifier: str | None = None
    total_tokens: int
    total_latency_ms: float
    embed_query_ms: float
    vector_search_ms: float
    keyword_search_ms: float
    fusion_ms: float
    reranking_ms: float
    generation_ms: float
    citation_db_ms: float
    created_at: datetime


class EndpointStat(BaseModel):
    """HTTP route latency and status summary from live request telemetry."""

    method: str
    path: str
    count: int
    error_count: int
    avg_ms: float
    p95_ms: float
    max_ms: float


class CorpusStats(BaseModel):
    """Document ingestion performance and corpus size stats."""

    total_documents: int
    completed_documents: int
    failed_documents: int
    processing_documents: int
    total_chunks: int
    avg_ingestion_ms: float


class OptimizationInsight(BaseModel):
    """Actionable latency or scaling recommendation derived from measured telemetry."""

    severity: str
    title: str
    detail: str
    estimated_impact: str


class EvaluationBenchmarkRow(BaseModel):
    """Benchmark row loaded from evaluation/results/experiment_results.json."""

    experiment: str
    chunk_size: int
    rerank_enabled: bool
    hit_rate_at_k: float
    mrr: float
    faithfulness: float
    refusal_accuracy: float
    avg_total_latency_ms: float


class AnalyticsOverviewResponse(BaseModel):
    """Complete payload for the in-app Grafana-style observability dashboard."""

    window_minutes: int
    active_config: dict[str, str | int | bool]
    cache_stats: dict[str, int | float]
    summary: LatencySummary
    steps: list[PipelineStepStat]
    traces: list[QueryTracePoint]
    endpoints: list[EndpointStat]
    corpus: CorpusStats
    insights: list[OptimizationInsight]
    evaluation_benchmarks: list[EvaluationBenchmarkRow] = []
