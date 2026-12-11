"""End-to-end query API, citation validation, refusal, and provider failure tests."""

from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ExternalProviderError
from app.core.security import hash_password
from app.db.models import User
from app.services.citations import validate_citations
from app.services.generation import INSUFFICIENT_CONTEXT_ANSWER, GenerationOutput, LLMProvider
from app.services.ingestion import ingest_document
from app.services.query_service import run_rag_query
from app.services.retrieval import RetrievedChunk
from tests.conftest import make_pdf_bytes, register_and_login


def test_end_to_end_query_with_citations_and_refusal(client: TestClient) -> None:
    headers = register_and_login(client, "qa@example.com")
    pdf_bytes = make_pdf_bytes(
        [
            "Employee handbook states that full-time staff receive 22 days of Paid Time Off annually.",
            "Business travel meals are reimbursed up to $85 per day with itemized receipts.",
        ]
    )
    up = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("handbook.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]

    # Grounded answer with citation
    ans = client.post(
        "/api/v1/query",
        headers=headers,
        json={
            "question": "How many Paid Time Off days do full-time staff receive?",
            "document_ids": [doc_id],
        },
    )
    assert ans.status_code == 200, ans.text
    payload = ans.json()
    assert payload["status"] == "answered"
    assert "22" in payload["answer"]
    assert len(payload["citations"]) >= 1
    assert payload["citations"][0]["document_id"] == doc_id
    assert payload["citations"][0]["filename"] == "handbook.pdf"
    assert payload["citations"][0]["page_number"] == 1
    assert len(payload["citations"][0]["bboxes"]) >= 1

    # Streaming SSE endpoint emits stages, tokens, and final complete event
    stream_res = client.post(
        "/api/v1/query/stream",
        headers=headers,
        json={
            "question": "How many Paid Time Off days do full-time staff receive?",
            "document_ids": [doc_id],
        },
    )
    assert stream_res.status_code == 200
    assert "event: stage" in stream_res.text
    assert "event: token" in stream_res.text
    assert "event: complete" in stream_res.text

    # Query log retrieval endpoint
    query_log = client.get(f"/api/v1/queries/{payload['query_id']}", headers=headers)
    assert query_log.status_code == 200
    assert query_log.json()["question"] == "How many Paid Time Off days do full-time staff receive?"

    # Reranking toggle off also works
    no_rerank = client.post(
        "/api/v1/query",
        headers=headers,
        json={"question": "What is the travel meal reimbursement limit?", "rerank": False},
    )
    assert no_rerank.status_code == 200
    assert no_rerank.json()["status"] == "answered"
    assert all(d["rerank_score"] is None for d in no_rerank.json()["retrieval_details"])

    # Insufficient context produces grounded refusal
    refusal = client.post(
        "/api/v1/query",
        headers=headers,
        json={"question": "What is the orbital velocity of Neptune around the Sun?"},
    )
    assert refusal.status_code == 200
    ref_body = refusal.json()
    assert ref_body["status"] == "insufficient_context"
    assert ref_body["answer"] == INSUFFICIENT_CONTEXT_ANSWER
    assert ref_body["citations"] == []


def test_citation_validator_rejects_hallucinated_ids() -> None:
    real_id = uuid4()
    fake_id = uuid4()
    doc_id = uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id=real_id,
            document_id=doc_id,
            filename="real.pdf",
            page_number=3,
            chunk_index=0,
            content="PostgreSQL PITR achieves a 5-minute RPO.",
        )
    ]
    raw_citations = [
        {"chunk_id": str(fake_id), "filename": "spoofed.pdf", "page_number": 99, "quoted_text": "Fake quote"},
        {
            "chunk_id": str(real_id),
            "filename": "wrong.pdf",
            "page_number": 99,
            "quoted_text": "PostgreSQL PITR achieves a 5-minute RPO.",
        },
    ]
    validated = validate_citations(raw_citations, chunks)
    assert len(validated) == 1
    assert validated[0].chunk_id == real_id
    # Authoritative metadata overrides spoofed LLM metadata
    assert validated[0].filename == "real.pdf"
    assert validated[0].page_number == 3


class FailingLLMProvider(LLMProvider):
    def generate(
        self, question: str, chunks: list[RetrievedChunk], max_context_tokens: int = 3000
    ) -> GenerationOutput:
        raise ExternalProviderError("Upstream LLM gateway timeout")


def test_llm_provider_failure_raises_502_error(db_session: Session, test_settings: Settings) -> None:
    user = User(email="llmfail@example.com", password_hash=hash_password("Pass1234!"))
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    pdf = make_pdf_bytes(["Kubernetes pods autoscale above 70 percent CPU."])
    ingest_document(db_session, user, "k8s.pdf", pdf, test_settings)

    try:
        run_rag_query(
            db=db_session,
            user=user,
            question="When do pods autoscale?",
            settings=test_settings,
            llm_provider=FailingLLMProvider(),
        )
        raise AssertionError("Expected ExternalProviderError")
    except ExternalProviderError as exc:
        assert exc.status_code == 502


def test_gemini_llm_provider_parses_structured_json(monkeypatch) -> None:
    import json

    import httpx

    from app.services.generation import GeminiLLMProvider, get_llm_provider

    chunk_id = uuid4()
    doc_id = uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id=chunk_id,
            document_id=doc_id,
            filename="cloud.pdf",
            page_number=2,
            chunk_index=0,
            content="PostgreSQL PITR achieves 5-minute RPO.",
        )
    ]

    class FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            payload = {
                "status": "answered",
                "answer": "PostgreSQL PITR achieves a 5-minute RPO.",
                "citations": [
                    {"chunk_id": str(chunk_id), "quoted_text": "PostgreSQL PITR achieves 5-minute RPO."}
                ],
            }
            return {
                "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}],
                "usageMetadata": {
                    "promptTokenCount": 120,
                    "candidatesTokenCount": 20,
                    "totalTokenCount": 140,
                },
            }

    monkeypatch.setattr(httpx.Client, "post", lambda self, url, headers, json: FakeResponse())
    cfg = Settings(llm_provider="gemini", gemini_api_key="test-gemini-key", llm_model="gemini-3.5-flash-lite")
    provider = get_llm_provider(cfg)
    assert isinstance(provider, GeminiLLMProvider)

    out = provider.generate("What is the RPO?", chunks)
    assert out.status == "answered"
    assert "5-minute RPO" in out.answer
    assert out.total_tokens == 140
    assert out.raw_citations[0]["chunk_id"] == str(chunk_id)


def test_gemini_llm_provider_falls_back_on_404_and_skips_thought_parts(monkeypatch) -> None:
    import httpx

    from app.services.generation import GeminiLLMProvider

    chunk_id = uuid4()
    doc_id = uuid4()
    chunks = [
        RetrievedChunk(
            chunk_id=chunk_id,
            document_id=doc_id,
            filename="cloud.pdf",
            page_number=2,
            chunk_index=0,
            content="PostgreSQL PITR achieves 5-minute RPO.",
        )
    ]
    seen_urls: list[str] = []

    class FakeResponse:
        def __init__(self, status_code: int, body: dict) -> None:
            self.status_code = status_code
            self._body = body
            self.request = httpx.Request("POST", "https://example.com")

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=self.request, response=self)

        def json(self) -> dict:
            return self._body

    def fake_post(self, url: str, headers: dict, json: dict) -> FakeResponse:
        seen_urls.append(url)
        if "gemini-2.5-flash" in url:
            return FakeResponse(404, {"error": {"code": 404}})
        import json as std_json

        payload = {
            "status": "answered",
            "answer": "5-minute RPO.",
            "citations": [
                {"chunk_id": str(chunk_id), "quoted_text": "PostgreSQL PITR achieves 5-minute RPO."}
            ],
        }
        return FakeResponse(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "internal thought"},
                                {"text": std_json.dumps(payload)},
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    provider = GeminiLLMProvider(api_key="test-key", model="gemini-2.5-flash")
    out = provider.generate("What is the RPO?", chunks)
    assert out.model_identifier == "gemini-3.5-flash-lite"
    assert len(seen_urls) == 2
    assert out.answer == "5-minute RPO."
