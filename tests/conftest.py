"""Shared pytest fixtures and helpers for DocuMind AI test suite."""

from collections.abc import Generator
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.db.database import Base, create_db_engine, get_db
from app.main import create_app


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a valid multi-page PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page(width=612, height=792)
        rect = pymupdf.Rect(54, 54, 558, 738)
        page.insert_textbox(rect, text, fontsize=10, fontname="helv")
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Provide isolated test settings backed by a temporary SQLite database."""
    db_path = tmp_path / "test_documind.db"
    return Settings(
        app_env="test",
        secret_key="test-secret-key-at-least-32-characters-long",
        database_url=f"sqlite:///{db_path.as_posix()}",
        upload_dir=tmp_path / "uploads",
        embedding_provider="local_hash",
        embedding_dimension=384,
        llm_provider="local_extractive",
        reranker_provider="lexical",
        reranker_enabled=True,
        chunk_size=256,
        chunk_overlap=50,
        max_upload_size_mb=1,
    )


@pytest.fixture()
def db_session(test_settings: Settings) -> Generator[Session, None, None]:
    """Create schema and yield a clean SQLAlchemy session per test."""
    engine = create_db_engine(test_settings.database_url)
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def client(test_settings: Settings, db_session: Session) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to the isolated test DB and settings."""
    app = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        yield db_session

    def override_get_settings() -> Settings:
        return test_settings

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = override_get_settings

    with TestClient(app) as test_client:
        yield test_client


def register_and_login(client: TestClient, email: str, password: str = "StrongPass123!") -> dict[str, str]:
    """Helper to register a user, log in, and return Authorization headers."""
    reg_res = client.post("/api/v1/auth/register", json={"email": email, "password": password})
    assert reg_res.status_code == 201, reg_res.text
    login_res = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login_res.status_code == 200, login_res.text
    token = login_res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
