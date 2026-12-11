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
  retrieval_details: RetrievalScoreDebug[];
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
