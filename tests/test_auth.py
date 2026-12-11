"""Authentication and JWT unit/integration tests."""

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.exceptions import AuthenticationError
from app.core.security import create_access_token, decode_access_token, hash_password, verify_password


def test_password_hashing_argon2id() -> None:
    hashed = hash_password("MySuperSecret99!")
    assert hashed != "MySuperSecret99!"
    assert hashed.startswith("$argon2")
    assert verify_password("MySuperSecret99!", hashed) is True
    assert verify_password("WrongPassword", hashed) is False


def test_jwt_validation_and_expiration(test_settings: Settings) -> None:
    user_id = "11111111-1111-1111-1111-111111111111"
    valid_token = create_access_token(user_id, test_settings)
    assert str(decode_access_token(valid_token, test_settings)) == user_id

    expired_token = create_access_token(user_id, test_settings, expires_delta=timedelta(minutes=-5))
    with pytest.raises(AuthenticationError):
        decode_access_token(expired_token, test_settings)

    with pytest.raises(AuthenticationError):
        decode_access_token("not.a.valid.jwt", test_settings)


def test_register_login_and_me_flow(client: TestClient) -> None:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "Alice@Example.com", "password": "Password123!"},
    )
    assert reg.status_code == 201
    assert reg.json()["email"] == "alice@example.com"

    dup = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@example.com", "password": "Password123!"},
    )
    assert dup.status_code == 409

    bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    good_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "Password123!"},
    )
    assert good_login.status_code == 200
    token = good_login.json()["access_token"]

    me_res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_res.status_code == 200
    assert me_res.json()["email"] == "alice@example.com"

    unauth = client.get("/api/v1/auth/me")
    assert unauth.status_code == 401


def test_demo_session_provisions_isolated_workspace(client: TestClient) -> None:
    demo = client.post("/api/v1/auth/demo")
    assert demo.status_code == 200, demo.text
    token = demo.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    docs = client.get("/api/v1/documents", headers=headers)
    assert docs.status_code == 200
    assert docs.json()["total"] >= 1


def test_settings_normalizes_render_postgres_urls() -> None:
    s1 = Settings(database_url="postgres://user:pass@dpg-123.oregon-postgres.render.com/documind")
    s2 = Settings(database_url="postgresql://user:pass@host:5432/documind")
    assert s1.database_url.startswith("postgresql+psycopg://")
    assert s2.database_url.startswith("postgresql+psycopg://")


def test_root_and_health_endpoints(client: TestClient) -> None:
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["status"] == "ok"
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"
