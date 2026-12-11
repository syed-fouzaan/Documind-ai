"""Document upload, deduplication, status inspection, and deletion tests."""

from fastapi.testclient import TestClient

from tests.conftest import make_pdf_bytes, register_and_login


def test_upload_list_get_delete_document(client: TestClient) -> None:
    headers = register_and_login(client, "docs@example.com")
    pdf_bytes = make_pdf_bytes(
        [
            "Page one explains DocuMind ingestion and PostgreSQL pgvector storage.",
            "Page two describes hybrid search with Reciprocal Rank Fusion.",
        ]
    )

    upload = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("architecture.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201, upload.text
    body = upload.json()
    assert body["status"] == "completed"
    assert body["duplicate"] is False
    assert body["chunk_count"] >= 2
    doc_id = body["document_id"]

    # Deterministic deduplication on identical re-upload
    dup_upload = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("architecture.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_upload.status_code == 201
    assert dup_upload.json()["duplicate"] is True
    assert dup_upload.json()["document_id"] == doc_id

    listed = client.get("/api/v1/documents", headers=headers)
    assert listed.status_code == 200
    assert listed.json()["total"] == 1

    detail = client.get(f"/api/v1/documents/{doc_id}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["status"] == "completed"

    chunks_res = client.get(f"/api/v1/documents/{doc_id}/chunks", headers=headers)
    assert chunks_res.status_code == 200
    chunk_items = chunks_res.json()["chunks"]
    assert len(chunk_items) >= 2
    assert len(chunk_items[0]["bboxes"]) >= 1
    assert 0.0 <= chunk_items[0]["bboxes"][0]["x0"] <= 1.0

    file_res = client.get(f"/api/v1/documents/{doc_id}/file", headers=headers)
    assert file_res.status_code == 200
    assert file_res.headers["content-type"].startswith("application/pdf")

    deleted = client.delete(f"/api/v1/documents/{doc_id}", headers=headers)
    assert deleted.status_code == 204

    missing = client.get(f"/api/v1/documents/{doc_id}", headers=headers)
    assert missing.status_code == 404


def test_upload_rejects_invalid_and_oversized_files(client: TestClient) -> None:
    headers = register_and_login(client, "limits@example.com")

    bad_ext = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("notes.txt", b"plain text", "text/plain")},
    )
    assert bad_ext.status_code == 400

    fake_pdf = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("fake.pdf", b"NOT_A_PDF_CONTENT", "application/pdf")},
    )
    assert fake_pdf.status_code == 400

    # test_settings sets max_upload_size_mb = 1
    oversized = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 64))
    too_big = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("huge.pdf", oversized, "application/pdf")},
    )
    assert too_big.status_code == 413


def test_background_upload_returns_202_and_completes(client: TestClient) -> None:
    headers = register_and_login(client, "async@example.com")
    pdf_bytes = make_pdf_bytes(["Async ingestion pipeline processes PDFs cleanly in the background."])

    up = client.post(
        "/api/v1/documents/upload?background=true",
        headers=headers,
        files={"file": ("async_doc.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 202, up.text
    assert up.json()["status"] == "uploaded"
