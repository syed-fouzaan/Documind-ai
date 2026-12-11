"""Sliding-window rate limiter protecting public demo and query endpoints."""

import time
from collections import defaultdict, deque
from threading import Lock

from fastapi import Request

from app.core.exceptions import DocuMindError


class RateLimitError(DocuMindError):
    """Raised when a caller exceeds the configured request rate limit."""

    status_code = 429
    error_code = "rate_limit_exceeded"


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str, limit: int, window_seconds: float = 60.0) -> None:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            bucket = self._events[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                raise RateLimitError(
                    f"Rate limit exceeded ({limit} requests per {int(window_seconds)}s). Please retry shortly."
                )
            bucket.append(now)

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


rate_limiter = SlidingWindowRateLimiter()


def client_ip_from_request(request: Request) -> str:
    """Resolve client IP respecting X-Forwarded-For behind Render/Netlify proxies."""
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
