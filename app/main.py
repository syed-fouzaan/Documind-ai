"""FastAPI application entrypoint."""

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth import router as auth_router
from app.api.documents import router as documents_router
from app.api.query import router as query_router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, request_id_ctx


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize logging and upload storage on application startup."""
    configure_logging()
    settings = get_settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    yield


def create_app() -> FastAPI:
    """Application factory creating and configuring the FastAPI instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="Production RAG platform with hybrid search, reranking, grounded citations, and evaluation.",
        lifespan=lifespan,
    )

    allowed_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        token = request_id_ctx.set(req_id)
        try:
            response = await call_next(request)
        finally:
            request_id_ctx.reset(token)
        response.headers["X-Request-ID"] = req_id
        return response

    register_exception_handlers(app)

    @app.get("/", tags=["health"])
    def root() -> dict[str, str]:
        """Root service summary pointing to health and API docs."""
        return {
            "service": settings.app_name,
            "status": "ok",
            "health": "/health",
            "docs": "/docs",
        }

    @app.get("/health", tags=["health"])
    def health_check() -> dict[str, str]:
        """Lightweight liveness/readiness endpoint."""
        return {"status": "ok", "environment": settings.app_env}

    app.include_router(auth_router)
    app.include_router(documents_router)
    app.include_router(query_router)
    return app


app = create_app()
