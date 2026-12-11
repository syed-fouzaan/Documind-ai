"""Reciprocal Rank Fusion (RRF) for combining hybrid retrieval rankings."""

from uuid import UUID

from app.services.retrieval import RetrievedChunk


def reciprocal_rank_fusion(
    vector_results: list[RetrievedChunk],
    keyword_results: list[RetrievedChunk],
    k: int = 60,
    limit: int = 40,
) -> list[RetrievedChunk]:
    """Fuse vector and keyword rankings via RRF(d) = sum(1 / (k + rank_i(d)))."""
    if k <= 0:
        raise ValueError("RRF ranking constant k must be positive.")

    merged: dict[UUID, RetrievedChunk] = {}
    rrf_scores: dict[UUID, float] = {}

    for rank, item in enumerate(vector_results, start=1):
        rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + (1.0 / (k + rank))
        merged[item.chunk_id] = item

    for rank, item in enumerate(keyword_results, start=1):
        rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + (1.0 / (k + rank))
        if item.chunk_id in merged:
            existing = merged[item.chunk_id]
            merged[item.chunk_id] = existing.with_scores(keyword_score=item.keyword_score)
        else:
            merged[item.chunk_id] = item

    fused = [
        chunk.with_scores(rrf_score=round(rrf_scores[chunk_id], 8)) for chunk_id, chunk in merged.items()
    ]
    fused.sort(key=lambda item: (-item.rrf_score, str(item.chunk_id)))
    return fused[:limit]
