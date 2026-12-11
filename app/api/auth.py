"""Authentication endpoints: register, login, and current user."""

from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError, BadRequestError, ConflictError
from app.core.rate_limit import client_ip_from_request, rate_limiter
from app.core.security import create_access_token, hash_password, verify_password
from app.db.database import get_db
from app.db.models import User
from app.schemas.auth import TokenResponse, UserLogin, UserRegister, UserResponse
from app.services.ingestion import ingest_document

router = APIRouter(prefix="/api/v1/auth", tags=["authentication"])


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def register(payload: UserRegister, db: Session = Depends(get_db)) -> User:
    """Register a new user with normalized email and Argon2id password hash."""
    normalized_email = payload.email.strip().lower()
    existing = db.scalar(select(User).where(User.email == normalized_email))
    if existing is not None:
        raise ConflictError("An account with this email already exists.")

    user = User(
        email=normalized_email,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@router.post("/login", response_model=TokenResponse)
def login(
    payload: UserLogin,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """Authenticate credentials and issue a signed JWT access token."""
    normalized_email = payload.email.strip().lower()
    user = db.scalar(select(User).where(User.email == normalized_email))
    if user is None or not verify_password(payload.password, user.password_hash):
        raise AuthenticationError("Invalid email or password.")

    token = create_access_token(subject=user.id, settings=settings)
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.access_token_expire_minutes,
    )


@router.get("/me", response_model=UserResponse)
def me(current_user: User = Depends(get_current_user)) -> User:
    """Return the currently authenticated user profile."""
    return current_user


@router.post("/demo", response_model=TokenResponse)
def create_demo_session(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """Provision an isolated ephemeral guest workspace pre-loaded with sample PDFs."""
    if not settings.demo_mode_enabled:
        raise BadRequestError("Guest demo mode is disabled.")
    if settings.rate_limit_enabled:
        rate_limiter.check(f"demo:{client_ip_from_request(request)}", limit=settings.demo_rate_limit_per_min)

    demo_email = f"demo-{uuid4().hex[:10]}@demo.documind.local"
    user = User(
        email=demo_email,
        password_hash=hash_password(uuid4().hex),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    sample_dir = Path(__file__).resolve().parent.parent.parent / "evaluation" / "sample_docs"
    if sample_dir.exists():
        for pdf_path in sorted(sample_dir.glob("*.pdf")):
            ingest_document(
                db=db,
                user=user,
                filename=pdf_path.name,
                content=pdf_path.read_bytes(),
                settings=settings,
            )

    token = create_access_token(subject=user.id, settings=settings)
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.access_token_expire_minutes,
    )
