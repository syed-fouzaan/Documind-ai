"""Citation verification ensuring every citation references actual retrieved chunks."""

import re
from typing import Any

from app.schemas.document import BoundingBox
from app.schemas.query import Citation
from app.services.retrieval import RetrievedChunk


def _best_supporting_quote(content: str, candidate_quote: str | None = None, max_len: int = 240) -> str:
    """Validate candidate quote against chunk content or extract a grounded snippet."""
    cleaned_content = " ".join(content.split())
    if candidate_quote:
        cleaned_quote = " ".join(candidate_quote.split())
        if cleaned_quote and cleaned_quote.lower() in cleaned_content.lower():
            return cleaned_quote[:max_len]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned_content) if s.strip()]
    if sentences:
        snippet = sentences[0]
        return snippet[:max_len]
    return cleaned_content[:max_len]


def validate_citations(
    raw_citations: list[dict[str, Any]],
    retrieved_chunks: list[RetrievedChunk],
) -> list[Citation]:
    """Validate LLM-produced citations strictly against retrieved chunks (never trusting LLM metadata)."""
    chunk_lookup = {str(chunk.chunk_id): chunk for chunk in retrieved_chunks}
    validated: list[Citation] = []
    seen_ids: set[str] = set()

    for entry in raw_citations:
        chunk_id = str(entry.get("chunk_id", "")).strip()
        if not chunk_id or chunk_id in seen_ids:
            continue
        chunk = chunk_lookup.get(chunk_id)
        if chunk is None:
            # Drop hallucinated or out-of-scope chunk identifiers.
            continue

        seen_ids.add(chunk_id)
        quoted_text = _best_supporting_quote(chunk.content, entry.get("quoted_text"))
        bboxes = [BoundingBox(**b) for b in chunk.bboxes if {"x0", "y0", "x1", "y1"} <= b.keys()]
        validated.append(
            Citation(
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                quoted_text=quoted_text,
                bboxes=bboxes,
            )
        )

    return validated
