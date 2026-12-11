"""Question answering and query history endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.config import Settings, get_settings
from app.core.exceptions import ResourceNotFoundError
from app.core.rate_limit import rate_limiter
from app.db.database import get_db
from app.db.models import QueryLog, User
from app.schemas.query import QueryLogListResponse, QueryLogResponse, QueryRequest, QueryResponse
from app.services.query_service import arun_rag_query, astream_rag_query

router = APIRouter(prefix="/api/v1", tags=["query"])


@router.get("/queries", response_model=QueryLogListResponse)
def list_queries(
    limit: int = 30,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> QueryLogListResponse:
    """List recent query logs owned by the authenticated user."""
    bounded_limit = max(1, min(limit, 100))
    records = list(
        db.scalars(
            select(QueryLog)
            .where(QueryLog.user_id == current_user.id)
            .order_by(QueryLog.created_at.desc())
            .limit(bounded_limit)
        ).all()
    )
    return QueryLogListResponse(
        queries=[QueryLogResponse.model_validate(r) for r in records],
        total=len(records),
    )


@router.post("/query", response_model=QueryResponse)
async def ask_question(
    payload: QueryRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> QueryResponse:
    """Execute async hybrid retrieval, optional reranking, and grounded answer generation."""
    if settings.rate_limit_enabled:
        rate_limiter.check(f"query:{current_user.id}", limit=settings.query_rate_limit_per_min)
    return await arun_rag_query(
        db=db,
        user=current_user,
        question=payload.question,
        settings=settings,
        document_ids=payload.document_ids,
        rerank_override=payload.rerank,
    )


@router.post("/query/stream")
async def stream_question(
    payload: QueryRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    """Stream pipeline stages, live answer tokens, and verified citations via Server-Sent Events."""
    if settings.rate_limit_enabled:
        rate_limiter.check(f"query:{current_user.id}", limit=settings.query_rate_limit_per_min)
    return StreamingResponse(
        astream_rag_query(
            db=db,
            user=current_user,
            question=payload.question,
            settings=settings,
            document_ids=payload.document_ids,
            rerank_override=payload.rerank,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/queries/{query_id}", response_model=QueryLogResponse)
def get_query_details(
    query_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> QueryLogResponse:
    """Fetch a persisted query log record owned by the authenticated user."""
    record = db.scalar(select(QueryLog).where(QueryLog.id == query_id, QueryLog.user_id == current_user.id))
    if record is None:
        raise ResourceNotFoundError("Query log not found.")
    return QueryLogResponse.model_validate(record)
