"""Token-aware page-preserving text chunking with parent context and bounding boxes."""

import re
from dataclasses import dataclass, field
from functools import lru_cache

import tiktoken

from app.services.extraction import ExtractedPage, TextBlock


@dataclass(frozen=True)
class TextChunk:
    """Single chunk of text traceable to its source page, parent context, and bounding boxes."""

    chunk_index: int
    page_number: int
    content: str
    token_count: int
    parent_content: str = ""
    bboxes: list[dict[str, float]] = field(default_factory=list)


class Tokenizer:
    """Wrapper around tiktoken with an offline regex fallback."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoding = None
        try:
            self._encoding = tiktoken.get_encoding(encoding_name)
        except Exception:
            self._encoding = None

    def encode(self, text: str) -> list[int | str]:
        if self._encoding is not None:
            return self._encoding.encode(text)
        return re.findall(r"\S+\s*", text)

    def decode(self, tokens: list[int | str]) -> str:
        if self._encoding is not None:
            return self._encoding.decode(tokens)  # type: ignore[arg-type]
        return "".join(str(t) for t in tokens)

    def count(self, text: str) -> int:
        return len(self.encode(text))


@lru_cache
def get_tokenizer() -> Tokenizer:
    """Return a cached tokenizer instance."""
    return Tokenizer()


def _split_long_text(text: str, chunk_size: int, overlap: int, tokenizer: Tokenizer) -> list[tuple[str, int]]:
    """Split a long block of text by token windows with overlap."""
    tokens = tokenizer.encode(text)
    if len(tokens) <= chunk_size:
        stripped = text.strip()
        return [(stripped, len(tokens))] if stripped else []

    step = max(1, chunk_size - overlap)
    results: list[tuple[str, int]] = []
    start = 0
    while start < len(tokens):
        window = tokens[start : start + chunk_size]
        decoded = tokenizer.decode(window).strip()
        if decoded:
            results.append((decoded, len(window)))
        if start + chunk_size >= len(tokens):
            break
        start += step
    return results


def _match_chunk_bboxes(chunk_text: str, blocks: list[TextBlock]) -> list[dict[str, float]]:
    """Find normalized PDF bounding boxes for text blocks overlapping the chunk."""
    if not blocks:
        return []

    chunk_words = set(re.findall(r"[a-z0-9]+", chunk_text.lower()))
    chunk_norm = " ".join(chunk_text.lower().split())
    matched: list[dict[str, float]] = []

    for block in blocks:
        block_norm = " ".join(block.text.lower().split())
        if not block_norm:
            continue
        if block_norm in chunk_norm or chunk_norm[:80] in block_norm:
            matched.append(block.bbox.to_dict())
            continue
        block_words = set(re.findall(r"[a-z0-9]+", block_norm))
        if block_words and len(block_words & chunk_words) / len(block_words) >= 0.35:
            matched.append(block.bbox.to_dict())

    return matched or [blocks[0].bbox.to_dict()]


def _build_parent_context(page_text: str, tokenizer: Tokenizer, max_parent_tokens: int = 1024) -> str:
    """Build bounded parent-level context for small-to-big retrieval expansion."""
    tokens = tokenizer.encode(page_text)
    if len(tokens) <= max_parent_tokens:
        return page_text
    return tokenizer.decode(tokens[:max_parent_tokens]).strip()


def chunk_pages(
    pages: list[ExtractedPage],
    chunk_size: int = 512,
    overlap: int = 50,
    tokenizer: Tokenizer | None = None,
) -> list[TextChunk]:
    """Split extracted pages into bounded-token chunks while preserving page and bbox metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    tok = tokenizer or get_tokenizer()
    chunks: list[TextChunk] = []
    chunk_index = 0

    for page in pages:
        parent_context = _build_parent_context(page.text, tok)
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", page.text) if p.strip()]
        if not paragraphs:
            continue

        current_parts: list[str] = []
        current_tokens = 0

        for para in paragraphs:
            para_tokens = tok.count(para)

            if para_tokens > chunk_size:
                if current_parts:
                    joined = "\n\n".join(current_parts).strip()
                    chunks.append(
                        TextChunk(
                            chunk_index=chunk_index,
                            page_number=page.page_number,
                            content=joined,
                            token_count=tok.count(joined),
                            parent_content=parent_context,
                            bboxes=_match_chunk_bboxes(joined, page.blocks),
                        )
                    )
                    chunk_index += 1
                    current_parts = []
                    current_tokens = 0

                for piece_text, piece_len in _split_long_text(para, chunk_size, overlap, tok):
                    chunks.append(
                        TextChunk(
                            chunk_index=chunk_index,
                            page_number=page.page_number,
                            content=piece_text,
                            token_count=piece_len,
                            parent_content=parent_context,
                            bboxes=_match_chunk_bboxes(piece_text, page.blocks),
                        )
                    )
                    chunk_index += 1
                continue

            if current_tokens + para_tokens > chunk_size and current_parts:
                joined = "\n\n".join(current_parts).strip()
                chunks.append(
                    TextChunk(
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        content=joined,
                        token_count=tok.count(joined),
                        parent_content=parent_context,
                        bboxes=_match_chunk_bboxes(joined, page.blocks),
                    )
                )
                chunk_index += 1

                if overlap > 0:
                    tail_tokens = tok.encode(joined)[-overlap:]
                    tail_text = tok.decode(tail_tokens).strip()
                    if tail_text and tok.count(tail_text) + para_tokens <= chunk_size:
                        current_parts = [tail_text, para]
                        current_tokens = tok.count("\n\n".join(current_parts))
                        continue

                current_parts = [para]
                current_tokens = para_tokens
            else:
                current_parts.append(para)
                current_tokens = tok.count("\n\n".join(current_parts))

        if current_parts:
            joined = "\n\n".join(current_parts).strip()
            chunks.append(
                TextChunk(
                    chunk_index=chunk_index,
                    page_number=page.page_number,
                    content=joined,
                    token_count=tok.count(joined),
                    parent_content=parent_context,
                    bboxes=_match_chunk_bboxes(joined, page.blocks),
                )
            )
            chunk_index += 1

    return chunks
