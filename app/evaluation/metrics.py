"""Evaluation metrics: Hit Rate@K, Mean Reciprocal Rank (MRR), and Faithfulness."""

import json
import re
from dataclasses import dataclass

import httpx

from app.services.generation import INSUFFICIENT_CONTEXT_ANSWER

FAITHFULNESS_JUDGE_PROMPT = """You are a strict faithfulness evaluator for a RAG system.
Given a generated answer and retrieved source passages, evaluate what fraction of factual claims
in the answer are directly supported by the retrieved passages.
Return JSON: {"score": <float between 0.0 and 1.0>, "supported_claims": <int>, "total_claims": <int>}"""

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


@dataclass(frozen=True)
class FaithfulnessEvaluatorConfig:
    """Explicitly documented configuration for faithfulness evaluation."""

    method: str = "deterministic_claim_support"
    model: str = "n/a"
    temperature: float = 0.0
    prompt: str = FAITHFULNESS_JUDGE_PROMPT


def hit_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Return 1.0 if at least one relevant chunk ID appears in the top K results, else 0.0."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    return 1.0 if any(cid in relevant_ids for cid in top_k) else 0.0


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str], k: int | None = None) -> float:
    """Return 1 / rank of the first relevant result (1-indexed), or 0.0 if absent."""
    if not relevant_ids:
        return 0.0
    candidates = retrieved_ids[:k] if k is not None else retrieved_ids
    for rank, cid in enumerate(candidates, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def compute_hit_rate(per_query_hits: list[float]) -> float:
    """Compute average Hit@K across all evaluated queries."""
    if not per_query_hits:
        return 0.0
    return sum(per_query_hits) / len(per_query_hits)


def compute_mrr(per_query_rr: list[float]) -> float:
    """Compute Mean Reciprocal Rank across all evaluated queries."""
    if not per_query_rr:
        return 0.0
    return sum(per_query_rr) / len(per_query_rr)


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = {t for t in tokens if t not in _STOPWORDS and len(t) > 1}
    return filtered or set(tokens)


def compute_faithfulness_deterministic(answer: str, contexts: list[str]) -> float:
    """Measure sentence-level claim support of an answer against retrieved contexts."""
    cleaned = answer.strip()
    if not cleaned:
        return 0.0
    if cleaned == INSUFFICIENT_CONTEXT_ANSWER:
        # A grounded refusal makes no unsupported external factual claims.
        return 1.0
    if not contexts:
        return 0.0

    combined_context = " ".join(contexts).lower()
    context_tokens = _content_tokens(combined_context)

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) > 5]
    if not sentences:
        sentences = [cleaned]

    supported = 0
    for sentence in sentences:
        # Direct substring match or high content-token support in retrieved context.
        if sentence.lower() in combined_context:
            supported += 1
            continue
        s_tokens = _content_tokens(sentence)
        if not s_tokens:
            supported += 1
            continue
        overlap_ratio = len(s_tokens & context_tokens) / len(s_tokens)
        if overlap_ratio >= 0.7:
            supported += 1

    return round(supported / len(sentences), 4)


def compute_faithfulness_llm(
    answer: str,
    contexts: list[str],
    api_key: str,
    model: str = "gpt-4o-mini",
    base_url: str = "https://api.openai.com/v1",
) -> float:
    """Optional LLM-as-judge faithfulness scorer (documented config, fallback-safe)."""
    if not contexts:
        return 1.0 if answer.strip() == INSUFFICIENT_CONTEXT_ANSWER else 0.0

    joined_context = "\n---\n".join(contexts)
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": FAITHFULNESS_JUDGE_PROMPT},
            {"role": "user", "content": f"Contexts:\n{joined_context}\n\nAnswer:\n{answer}"},
        ],
    }
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
        )
    resp.raise_for_status()
    data = json.loads(resp.json()["choices"][0]["message"]["content"])
    score = float(data["score"])
    return max(0.0, min(1.0, round(score, 4)))
