"""In-memory ring buffer tracking per-endpoint HTTP request latency and throughput."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock


@dataclass(frozen=True)
class HttpMetricSample:
    """Single HTTP request latency observation."""

    method: str
    path: str
    status_code: int
    duration_ms: float
    timestamp: datetime


class RequestTelemetryStore:
    """Thread-safe bounded ring buffer for recent HTTP request metrics."""

    def __init__(self, maxlen: int = 500) -> None:
        self._samples: deque[HttpMetricSample] = deque(maxlen=maxlen)
        self._lock = Lock()

    def record(self, method: str, path: str, status_code: int, duration_ms: float) -> None:
        sample = HttpMetricSample(
            method=method,
            path=path,
            status_code=status_code,
            duration_ms=round(duration_ms, 2),
            timestamp=datetime.now(timezone.utc),
        )
        with self._lock:
            self._samples.append(sample)

    def snapshot(self) -> list[HttpMetricSample]:
        with self._lock:
            return list(self._samples)


http_telemetry = RequestTelemetryStore()
