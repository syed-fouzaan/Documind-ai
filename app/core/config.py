"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for DocuMind AI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "DocuMind AI"
    app_env: Literal["development", "test", "production"] = "development"
    debug: bool = False
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
    secret_key: str = Field(
        default="dev-insecure-secret-key-change-me-in-production-32bytes",
        min_length=16,
    )
    access_token_expire_minutes: int = Field(default=30, ge=1)
    max_upload_size_mb: int = Field(default=20, ge=1)
    upload_dir: Path = Path("./data/uploads")

    # Database
    database_url: str = "postgresql+psycopg://documind:documind@localhost:5432/documind"

    @field_validator("database_url", mode="before")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        """Normalize postgres:// and postgresql:// URLs to use psycopg v3 driver."""
        if not isinstance(value, str):
            return value
        trimmed = value.strip()
        if trimmed.startswith("postgres://"):
            return "postgresql+psycopg://" + trimmed[len("postgres://") :]
        if trimmed.startswith("postgresql://"):
            return "postgresql+psycopg://" + trimmed[len("postgresql://") :]
        return trimmed

    # LLM Provider
    llm_provider: str = "local_extractive"
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_model: str = "gemini-3.5-flash-lite"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 800
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2

    # Embedding Provider
    embedding_provider: str = "local_hash"
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = Field(default=384, ge=8)
    embedding_timeout_seconds: float = 30.0
    embedding_max_retries: int = 2

    # Optional unified Google Gemini API key fallback
    gemini_api_key: str = ""

    # Chunking
    chunk_size: int = Field(default=512, ge=32)
    chunk_overlap: int = Field(default=50, ge=0)

    # Retrieval & Reranking
    keyword_backend: Literal["bm25", "postgres_fts"] = "bm25"
    contextual_retrieval_enabled: bool = True
    vector_top_k: int = Field(default=20, ge=1)
    keyword_top_k: int = Field(default=20, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    reranker_enabled: bool = True
    reranker_provider: str = "cross_encoder"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_input_k: int = Field(default=40, ge=1)
    reranker_output_k: int = Field(default=5, ge=1)
    max_context_tokens: int = Field(default=3000, ge=256)

    # Demo, Rate Limiting & Optional Async Queue
    demo_mode_enabled: bool = True
    rate_limit_enabled: bool = False
    demo_rate_limit_per_min: int = Field(default=12, ge=1)
    query_rate_limit_per_min: int = Field(default=30, ge=1)
    embedding_cache_enabled: bool = True
    redis_url: str = ""

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum allowed upload payload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
