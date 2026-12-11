"""Cross-encoder and configurable reranking over fused retrieval candidates."""

import re
from abc import ABC, abstractmethod

from app.core.config import Settings
from app.services.retrieval import RetrievedChunk


class Reranker(ABC):
    """Abstract reranker interface scoring question-chunk relevance."""

    @abstractmethod
    def rerank(
        self,
        question: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score and reorder candidate chunks without overwriting retrieval scores."""


class CrossEncoderReranker(Reranker):
    """HuggingFace sentence-transformers CrossEncoder reranker with lazy model loading."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        question: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = self._load_model()
        pairs = [(question, c.content) for c in candidates]
        scores = model.predict(pairs)
        reranked = [
            cand.with_scores(rerank_score=round(float(score), 6))
            for cand, score in zip(candidates, scores, strict=True)
        ]
        reranked.sort(key=lambda item: item.rerank_score or 0.0, reverse=True)
        return reranked[:top_k]


class LexicalCrossReranker(Reranker):
    """Fast deterministic cross-interaction reranker for offline/local environments and tests."""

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
            "how",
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
            "what",
            "when",
            "where",
            "which",
            "who",
            "why",
            "will",
            "with",
        }
    )

    @classmethod
    def _terms(cls, text: str) -> list[str]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        filtered = [t for t in tokens if t not in cls._STOPWORDS and len(t) > 1]
        return filtered or tokens

    def rerank(
        self,
        question: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        q_terms = self._terms(question)
        q_set = set(q_terms)
        q_bigrams = set(zip(q_terms, q_terms[1:]))

        reranked: list[RetrievedChunk] = []
        for cand in candidates:
            c_terms = self._terms(cand.content)
            c_set = set(c_terms)
            c_bigrams = set(zip(c_terms, c_terms[1:]))

            term_recall = (len(q_set & c_set) / len(q_set)) if q_set else 0.0
            bigram_recall = (len(q_bigrams & c_bigrams) / len(q_bigrams)) if q_bigrams else 0.0

            # Exact phrase or multi-term proximity boost.
            phrase_bonus = 0.0
            q_clean = " ".join(q_terms)
            c_clean = " ".join(c_terms)
            if q_clean and q_clean in c_clean:
                phrase_bonus = 0.25

            # Weighted cross-interaction score combined with normalized RRF prior.
            score = (
                (0.55 * term_recall)
                + (0.25 * bigram_recall)
                + phrase_bonus
                + (0.20 * min(1.0, cand.rrf_score * 30.0))
            )
            reranked.append(cand.with_scores(rerank_score=round(score, 6)))

        reranked.sort(key=lambda item: (-(item.rerank_score or 0.0), -item.rrf_score, str(item.chunk_id)))
        return reranked[:top_k]


def get_reranker(settings: Settings) -> Reranker:
    """Instantiate the configured reranker backend."""
    provider = settings.reranker_provider.strip().lower()
    if provider == "lexical":
        return LexicalCrossReranker()
    if provider == "cross_encoder":
        try:
            import sentence_transformers  # noqa: F401

            return CrossEncoderReranker(model_name=settings.reranker_model)
        except ImportError:
            return LexicalCrossReranker()
    return LexicalCrossReranker()
