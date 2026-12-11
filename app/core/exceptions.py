"""Domain exceptions and FastAPI error handlers."""

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger("documind.exceptions")


class DocuMindError(Exception):
    """Base application exception with HTTP status and safe client message."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: str = "internal_error"

    def __init__(self, message: str, status_code: int | None = None, error_code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code


class AuthenticationError(DocuMindError):
    """Raised when credentials or JWT tokens are invalid or missing."""

    status_code = status.HTTP_401_UNAUTHORIZED
    error_code = "authentication_failed"


class ConflictError(DocuMindError):
    """Raised on conflicting resource creation such as duplicate email."""

    status_code = status.HTTP_409_CONFLICT
    error_code = "resource_conflict"


class ResourceNotFoundError(DocuMindError):
    """Raised when a requested resource does not exist or is not owned by the caller."""

    status_code = status.HTTP_404_NOT_FOUND
    error_code = "not_found"


class BadRequestError(DocuMindError):
    """Raised on malformed input files or invalid request semantics."""

    status_code = status.HTTP_400_BAD_REQUEST
    error_code = "bad_request"


class PayloadTooLargeError(DocuMindError):
    """Raised when an uploaded file exceeds configured size limits."""

    status_code = status.HTTP_413_CONTENT_TOO_LARGE
    error_code = "payload_too_large"


class ExternalProviderError(DocuMindError):
    """Raised when an upstream embedding or LLM provider fails."""

    status_code = status.HTTP_502_BAD_GATEWAY
    error_code = "external_provider_error"


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers that never leak stack traces or secrets."""

    @app.exception_handler(DocuMindError)
    async def handle_domain_error(request: Request, exc: DocuMindError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        headers: dict[str, str] = {}
        if exc.status_code == status.HTTP_401_UNAUTHORIZED:
            headers["WWW-Authenticate"] = "Bearer"
        elif exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS:
            headers["Retry-After"] = "60"
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.error_code,
                    "message": exc.message,
                    "request_id": request_id,
                }
            },
            headers=headers or None,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception("Unhandled server error request_id=%s", request_id)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": {
                    "code": "internal_server_error",
                    "message": "An unexpected internal error occurred.",
                    "request_id": request_id,
                }
            },
        )
