"""Security tests: multi-tenant isolation, invalid/expired JWT, and malformed files."""

from datetime import timedelta

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.security import create_access_token
from tests.conftest import make_pdf_bytes, register_and_login


def test_cross_user_isolation(client: TestClient) -> None:
    headers_a = register_and_login(client, "usera@example.com")
    headers_b = register_and_login(client, "userb@example.com")

    secret_pdf = make_pdf_bytes(["Project Falcon launch code is DELTA-9981 on page one."])
    up_a = client.post(
        "/api/v1/documents/upload",
        headers=headers_a,
        files={"file": ("falcon.pdf", secret_pdf, "application/pdf")},
    )
    assert up_a.status_code == 201
    doc_id_a = up_a.json()["document_id"]

    # User A queries successfully and receives a query_id
    q_a = client.post(
        "/api/v1/query",
        headers=headers_a,
        json={"question": "What is the Project Falcon launch code?"},
    )
    assert q_a.status_code == 200
    assert q_a.json()["status"] == "answered"
    query_id_a = q_a.json()["query_id"]

    # User B cannot see, fetch, delete, or query User A's document or query log
    list_b = client.get("/api/v1/documents", headers=headers_b)
    assert list_b.status_code == 200
    assert list_b.json()["total"] == 0

    assert client.get(f"/api/v1/documents/{doc_id_a}", headers=headers_b).status_code == 404
    assert client.get(f"/api/v1/documents/{doc_id_a}/chunks", headers=headers_b).status_code == 404
    assert client.get(f"/api/v1/documents/{doc_id_a}/file", headers=headers_b).status_code == 404
    assert client.delete(f"/api/v1/documents/{doc_id_a}", headers=headers_b).status_code == 404
    assert client.get(f"/api/v1/queries/{query_id_a}", headers=headers_b).status_code == 404

    queries_b = client.get("/api/v1/queries", headers=headers_b)
    assert queries_b.status_code == 200
    assert queries_b.json()["total"] == 0

    q_b_scoped = client.post(
        "/api/v1/query",
        headers=headers_b,
        json={"question": "What is the Project Falcon launch code?", "document_ids": [doc_id_a]},
    )
    assert q_b_scoped.status_code == 404

    # Unscoped query by User B must NOT leak User A's chunks
    q_b_unscoped = client.post(
        "/api/v1/query",
        headers=headers_b,
        json={"question": "What is the Project Falcon launch code?"},
    )
    assert q_b_unscoped.status_code == 200
    assert q_b_unscoped.json()["status"] == "insufficient_context"
    assert q_b_unscoped.json()["citations"] == []


def test_expired_and_tampered_tokens_rejected(client: TestClient, test_settings: Settings) -> None:
    expired = create_access_token(
        "22222222-2222-2222-2222-222222222222",
        test_settings,
        expires_delta=timedelta(minutes=-1),
    )
    res_exp = client.get("/api/v1/documents", headers={"Authorization": f"Bearer {expired}"})
    assert res_exp.status_code == 401

    res_bad = client.get("/api/v1/documents", headers={"Authorization": "Bearer invalid.jwt.token"})
    assert res_bad.status_code == 401
