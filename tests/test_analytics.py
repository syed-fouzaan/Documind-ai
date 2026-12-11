"""Tests for the Grafana-style step-level telemetry and analytics API."""

from fastapi.testclient import TestClient

from tests.conftest import make_pdf_bytes, register_and_login


def test_analytics_overview_tracks_step_timings_and_isolates_users(client: TestClient) -> None:
    headers_a = register_and_login(client, "obs_a@example.com")
    headers_b = register_and_login(client, "obs_b@example.com")

    empty_res = client.get("/api/v1/analytics/overview", headers=headers_a)
    assert empty_res.status_code == 200
    assert empty_res.json()["summary"]["total_queries"] == 0
    assert len(empty_res.json()["insights"]) == 1

    pdf_bytes = make_pdf_bytes(
        ["DocuMind observability records embed, vector, BM25, rerank, and LLM timings."]
    )
    up = client.post(
        "/api/v1/documents/upload",
        headers=headers_a,
        files={"file": ("telemetry.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201

    q_res = client.post(
        "/api/v1/query",
        headers=headers_a,
        json={"question": "What timings does DocuMind observability record?"},
    )
    assert q_res.status_code == 200
    q_body = q_res.json()
    assert "embed_query_ms" in q_body["stage_timings"]
    assert "vector_search_ms" in q_body["stage_timings"]
    assert "keyword_search_ms" in q_body["stage_timings"]

    overview_a = client.get("/api/v1/analytics/overview?window_minutes=60", headers=headers_a)
    assert overview_a.status_code == 200
    body_a = overview_a.json()
    assert body_a["summary"]["total_queries"] == 1
    assert body_a["corpus"]["completed_documents"] == 1
    assert len(body_a["steps"]) == 7
    assert len(body_a["traces"]) == 1
    assert any(ep["path"] == "/api/v1/query" for ep in body_a["endpoints"])

    # User B must not see User A's queries or documents in analytics
    overview_b = client.get("/api/v1/analytics/overview", headers=headers_b)
    assert overview_b.status_code == 200
    assert overview_b.json()["summary"]["total_queries"] == 0
    assert overview_b.json()["corpus"]["total_documents"] == 0
    assert len(body_a["evaluation_benchmarks"]) == 4
    assert "hit_rate_pct" in body_a["cache_stats"]


def test_embedding_cache_rate_limiter_and_incremental_sse_parser(client: TestClient) -> None:
    from app.core.rate_limit import RateLimitError, SlidingWindowRateLimiter
    from app.services.cache import TTLCache
    from app.services.generation import _IncrementalJsonAnswerExtractor

    cache: TTLCache[list[float]] = TTLCache(maxsize=4, ttl_seconds=60.0)
    cache.set("k1", [1.0, 2.0])
    assert cache.get("k1") == [1.0, 2.0]
    assert cache.get("missing") is None
    assert cache.stats()["hits"] == 1
    assert cache.stats()["misses"] == 1

    limiter = SlidingWindowRateLimiter()
    limiter.check("u1", limit=2, window_seconds=60.0)
    limiter.check("u1", limit=2, window_seconds=60.0)
    try:
        limiter.check("u1", limit=2, window_seconds=60.0)
        raise AssertionError("Expected RateLimitError")
    except RateLimitError as exc:
        assert exc.status_code == 429

    extractor = _IncrementalJsonAnswerExtractor()
    pieces = ['{"status":"answered","ans', 'wer":"Hello\\n', '\\"DocuMind\\"!', '","citations":[]}']
    streamed = "".join(extractor.feed(p) for p in pieces)
    assert streamed == 'Hello\n"DocuMind"!'
