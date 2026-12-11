export interface User {
  id: string;
  email: string;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in_minutes: number;
}

export type DocumentStatus = "uploaded" | "processing" | "completed" | "failed";

export interface DocumentItem {
  id: string;
  user_id: string;
  filename: string;
  file_hash: string;
  status: DocumentStatus;
  error_message: string | null;
  ingestion_duration_ms: number | null;
  created_at: string;
  processed_at: string | null;
}

export interface DocumentUploadResponse {
  document_id: string;
  filename: string;
  status: DocumentStatus;
  duplicate: boolean;
  chunk_count: number;
  error_message: string | null;
}

export interface DocumentListResponse {
  documents: DocumentItem[];
  total: number;
}

export interface BoundingBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface DocumentChunk {
  id: string;
  document_id: string;
  chunk_index: number;
  page_number: number;
  content: string;
  bboxes?: BoundingBox[];
}

export interface DocumentChunksResponse {
  document_id: string;
  filename: string;
  chunks: DocumentChunk[];
}

export interface Citation {
  document_id: string;
  filename: string;
  page_number: number;
  chunk_id: string;
  quoted_text: string;
  bboxes?: BoundingBox[];
}

export interface RetrievalScoreDebug {
  chunk_id: string;
  document_id: string;
  page_number: number;
  vector_score: number | null;
  keyword_score: number | null;
  rrf_score: number;
  rerank_score: number | null;
}

export type QueryStatus = "answered" | "insufficient_context";

export interface QueryResponse {
  query_id: string;
  answer: string;
  citations: Citation[];
  status: QueryStatus;
  retrieval_latency_ms: number;
  reranking_latency_ms: number;
  generation_latency_ms: number;
  total_latency_ms: number;
  stage_timings?: Record<string, number>;
  retrieval_details: RetrievalScoreDebug[];
}

export interface LatencySummary {
  total_queries: number;
  answered_queries: number;
  refused_queries: number;
  error_queries: number;
  avg_ms: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  total_tokens: number;
  avg_tokens_per_query: number;
  estimated_cost_usd: number;
  queries_per_minute: number;
}

export interface PipelineStepStat {
  step_key: string;
  label: string;
  avg_ms: number;
  p95_ms: number;
  share_pct: number;
  category: string;
}

export interface QueryTracePoint {
  query_id: string;
  request_id: string;
  question: string;
  status: string;
  model_identifier: string | null;
  total_tokens: number;
  total_latency_ms: number;
  embed_query_ms: number;
  vector_search_ms: number;
  keyword_search_ms: number;
  fusion_ms: number;
  reranking_ms: number;
  generation_ms: number;
  citation_db_ms: number;
  created_at: string;
}

export interface EndpointStat {
  method: string;
  path: string;
  count: number;
  error_count: number;
  avg_ms: number;
  p95_ms: number;
  max_ms: number;
}

export interface CorpusStats {
  total_documents: number;
  completed_documents: number;
  failed_documents: number;
  processing_documents: number;
  total_chunks: number;
  avg_ingestion_ms: number;
}

export interface OptimizationInsight {
  severity: string;
  title: string;
  detail: string;
  estimated_impact: string;
}

export interface EvaluationBenchmarkRow {
  experiment: string;
  chunk_size: number;
  rerank_enabled: boolean;
  hit_rate_at_k: number;
  mrr: number;
  faithfulness: number;
  refusal_accuracy: number;
  avg_total_latency_ms: number;
}

export interface AnalyticsOverviewResponse {
  window_minutes: number;
  active_config: Record<string, string | number | boolean>;
  cache_stats: { size: number; hits: number; misses: number; hit_rate_pct: number };
  summary: LatencySummary;
  steps: PipelineStepStat[];
  traces: QueryTracePoint[];
  endpoints: EndpointStat[];
  corpus: CorpusStats;
  insights: OptimizationInsight[];
  evaluation_benchmarks: EvaluationBenchmarkRow[];
}

export interface QueryLogItem {
  id: string;
  request_id: string;
  user_id: string;
  question: string;
  answer: string;
  status: QueryStatus;
  citations_json: Citation[];
  retrieved_chunk_ids: string[];
  model_identifier: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  retrieval_latency_ms: number;
  reranking_latency_ms: number;
  generation_latency_ms: number;
  total_latency_ms: number;
  error_status: string | null;
  created_at: string;
}

export interface QueryLogListResponse {
  queries: QueryLogItem[];
  total: number;
}
