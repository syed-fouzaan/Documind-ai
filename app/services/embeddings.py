"""Configurable embedding providers with strict dimension validation and retries."""

import asyncio
import hashlib
import math
import re
import time
from abc import ABC, abstractmethod

import anyio
import httpx

from app.core.config import Settings
from app.core.exceptions import ExternalProviderError


class EmbeddingProvider(ABC):
    """Abstract interface for text embedding generation."""

    dimension: int

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a batch of passages."""

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding vector for a single search query."""
        vectors = self.embed_texts([text])
        return vectors[0]

    async def aembed_texts(self, texts: list[str]) -> list[list[float]]:
        """Async passage embedding (subclasses may override with native async HTTP)."""
        return await anyio.to_thread.run_sync(self.embed_texts, texts)

    async def aembed_query(self, text: str) -> list[float]:
        """Async single-query embedding without blocking the event loop."""
        vectors = await self.aembed_texts([text])
        return vectors[0]


def validate_embedding_dimensions(vectors: list[list[float]], expected_dim: int) -> None:
    """Verify every generated embedding matches the configured vector column dimension."""
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dim:
            raise ExternalProviderError(
                f"Embedding dimension mismatch at index {idx}: expected {expected_dim}, got {len(vec)}."
            )


class LocalHashEmbeddingProvider(EmbeddingProvider):
    """Deterministic local n-gram feature-hashing embeddings for offline dev, tests, and benchmarks."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        normalized = text.lower()
        words = re.findall(r"[a-z0-9]+", normalized)

        features: list[tuple[str, float]] = []
        for w in words:
            features.append((f"w:{w}", 1.5))
            if len(w) >= 4:
                for i in range(len(w) - 2):
                    features.append((f"c:{w[i : i + 3]}", 0.5))
        for i in range(len(words) - 1):
            features.append((f"b:{words[i]}_{words[i + 1]}", 1.2))

        if not features:
            vec[0] = 1.0
            return vec

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "big")
            bucket = raw % self.dimension
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = [self._embed_one(t) for t in texts]
        validate_embedding_dimensions(vectors, self.dimension)
        return vectors


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI / OpenAI-compatible HTTP embedding provider with retry policy."""

    def __init__(
        self,
        api_key: str,
        model: str,
        dimension: int,
        base_url: str = "",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ExternalProviderError("Embedding provider API key is not configured.")
        self.api_key = api_key
        self.model = model
        self.dimension = dimension
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self.model,
            "input": texts,
        }
        if "text-embedding-3" in self.model or "gemini" in self.model:
            payload["dimensions"] = self.dimension

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    response = client.post(url, headers=headers, json=payload)
                if response.status_code >= 500 or response.status_code == 429:
                    raise httpx.HTTPStatusError(
                        f"Upstream status {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                data = response.json()
                items = sorted(data["data"], key=lambda item: item["index"])
                vectors = [[float(x) for x in item["embedding"]] for item in items]
                validate_embedding_dimensions(vectors, self.dimension)
                return vectors
            except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))

        raise ExternalProviderError("Embedding provider request failed after retries.") from last_exc

    async def aembed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {"model": self.model, "input": texts}
        if "text-embedding-3" in self.model or "gemini" in self.model:
            payload["dimensions"] = self.dimension

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    response = await client.post(url, headers=headers, json=payload)
                if response.status_code >= 500 or response.status_code == 429:
                    raise httpx.HTTPStatusError(
                        f"Upstream status {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                data = response.json()
                items = sorted(data["data"], key=lambda item: item["index"])
                vectors = [[float(x) for x in item["embedding"]] for item in items]
                validate_embedding_dimensions(vectors, self.dimension)
                return vectors
            except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))

        raise ExternalProviderError("Embedding provider request failed after retries.") from last_exc


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini native batchEmbedContents embedding provider with dimension control."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimension: int = 768,
        base_url: str = "",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ExternalProviderError("Gemini API key is not configured for embeddings.")
        self.api_key = api_key
        self.model = model.removeprefix("models/")
        self.dimension = dimension
        self.base_url = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        url = f"{self.base_url}/models/{self.model}:batchEmbedContents"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        requests_payload = [
            {
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": self.dimension,
            }
            for text in texts
        ]
        payload = {"requests": requests_payload}

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    response = client.post(url, headers=headers, json=payload)
                if response.status_code >= 500 or response.status_code == 429:
                    raise httpx.HTTPStatusError(
                        f"Upstream status {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                data = response.json()
                vectors = [[float(x) for x in item["values"]] for item in data["embeddings"]]
                validate_embedding_dimensions(vectors, self.dimension)
                return vectors
            except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))

        raise ExternalProviderError("Gemini embedding provider request failed after retries.") from last_exc

    async def aembed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        url = f"{self.base_url}/models/{self.model}:batchEmbedContents"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": text}]},
                    "outputDimensionality": self.dimension,
                }
                for text in texts
            ]
        }

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    response = await client.post(url, headers=headers, json=payload)
                if response.status_code >= 500 or response.status_code == 429:
                    raise httpx.HTTPStatusError(
                        f"Upstream status {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                data = response.json()
                vectors = [[float(x) for x in item["values"]] for item in data["embeddings"]]
                validate_embedding_dimensions(vectors, self.dimension)
                return vectors
            except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))

        raise ExternalProviderError("Gemini embedding provider request failed after retries.") from last_exc


def get_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured embedding provider."""
    provider_name = settings.embedding_provider.strip().lower()
    if provider_name in ("local_hash", "local", "mock"):
        return LocalHashEmbeddingProvider(dimension=settings.embedding_dimension)
    if provider_name in ("gemini", "google"):
        return GeminiEmbeddingProvider(
            api_key=settings.embedding_api_key or settings.gemini_api_key,
            model=settings.embedding_model or "gemini-embedding-001",
            dimension=settings.embedding_dimension,
            base_url=settings.embedding_base_url,
            timeout_seconds=settings.embedding_timeout_seconds,
            max_retries=settings.embedding_max_retries,
        )
    if provider_name in ("openai", "openai_compatible"):
        return OpenAIEmbeddingProvider(
            api_key=settings.embedding_api_key,
            model=settings.embedding_model,
            dimension=settings.embedding_dimension,
            base_url=settings.embedding_base_url,
            timeout_seconds=settings.embedding_timeout_seconds,
            max_retries=settings.embedding_max_retries,
        )
    raise ExternalProviderError(f"Unsupported embedding provider: {settings.embedding_provider}")
