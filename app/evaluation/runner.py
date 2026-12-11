"""Reproducible 4-experiment RAG evaluation matrix runner."""

import json
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.security import hash_password
from app.db.database import Base, create_db_engine
from app.db.models import DocumentChunk, User
from app.evaluation.dataset import EvaluationDataset, EvaluationQuestion, load_evaluation_dataset
from app.evaluation.metrics import (
    FaithfulnessEvaluatorConfig,
    compute_faithfulness_deterministic,
    compute_hit_rate,
    compute_mrr,
    hit_at_k,
    reciprocal_rank,
)
from app.services.embeddings import EmbeddingProvider, get_embedding_provider
from app.services.generation import LLMProvider, get_llm_provider
from app.services.ingestion import ingest_document
from app.services.query_service import run_rag_query
from app.services.reranking import Reranker, get_reranker


@dataclass(frozen=True)
class ExperimentConfig:
    """Single experiment configuration in the 2x2 chunk-size/reranking matrix."""

    name: str
    chunk_size: int
    chunk_overlap: int
    rerank_enabled: bool


DEFAULT_EXPERIMENTS: tuple[ExperimentConfig, ...] = (
    ExperimentConfig(name="A", chunk_size=256, chunk_overlap=50, rerank_enabled=False),
    ExperimentConfig(name="B", chunk_size=256, chunk_overlap=50, rerank_enabled=True),
    ExperimentConfig(name="C", chunk_size=512, chunk_overlap=50, rerank_enabled=False),
    ExperimentConfig(name="D", chunk_size=512, chunk_overlap=50, rerank_enabled=True),
)


@dataclass
class ExperimentResult:
    """Measured retrieval, faithfulness, refusal, and latency metrics for one configuration."""

    experiment: str
    chunk_size: int
    chunk_overlap: int
    rerank_enabled: bool
    total_questions: int
    answerable_questions: int
    unanswerable_questions: int
    total_chunks: int
    hit_rate_at_k: float
    mrr: float
    faithfulness: float
    refusal_accuracy: float
    avg_retrieval_latency_ms: float
    avg_reranking_latency_ms: float
    avg_total_latency_ms: float
    top_k: int


def resolve_relevant_chunk_ids(
    db: Session,
    question: EvaluationQuestion,
    filename_to_doc_id: dict[str, UUID],
) -> set[str]:
    """Resolve relevant chunk IDs via explicit IDs or ground-truth document/evidence matching."""
    if question.relevant_chunk_ids:
        return set(question.relevant_chunk_ids)

    doc_id = filename_to_doc_id.get(question.expected_document)
    if doc_id is None:
        return set()

    stmt = select(DocumentChunk).where(DocumentChunk.document_id == doc_id)
    if question.expected_page is not None:
        stmt = stmt.where(DocumentChunk.page_number == question.expected_page)

    chunks = list(db.scalars(stmt).all())
    evidence_norm = " ".join(question.expected_evidence.lower().split())
    matched: set[str] = set()
    for chunk in chunks:
        chunk_norm = " ".join(chunk.content.lower().split())
        if evidence_norm and evidence_norm in chunk_norm:
            matched.add(str(chunk.id))

    if not matched and question.expected_page is not None:
        # Fallback to page-level match when an evidence span straddles a chunk boundary.
        matched = {str(chunk.id) for chunk in chunks}
    return matched


def run_experiment(
    exp: ExperimentConfig,
    dataset: EvaluationDataset,
    pdf_files: dict[str, bytes],
    base_settings: Settings,
    embedding_provider: EmbeddingProvider | None = None,
    reranker: Reranker | None = None,
    llm_provider: LLMProvider | None = None,
) -> ExperimentResult:
    """Ingest corpus and execute all evaluation queries for a single experiment."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_url = f"sqlite:///{(tmp_path / 'eval.db').as_posix()}"
        exp_settings = base_settings.model_copy(
            update={
                "database_url": db_url,
                "upload_dir": tmp_path / "uploads",
                "chunk_size": exp.chunk_size,
                "chunk_overlap": exp.chunk_overlap,
                "reranker_enabled": exp.rerank_enabled,
            }
        )

        engine = create_db_engine(db_url)
        Base.metadata.create_all(bind=engine)
        SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

        emb = embedding_provider or get_embedding_provider(exp_settings)
        rr = reranker or get_reranker(exp_settings)
        llm = llm_provider or get_llm_provider(exp_settings)

        with SessionLocal() as db:
            user = User(email="eval@documind.local", password_hash=hash_password("EvalPass123!"))
            db.add(user)
            db.commit()
            db.refresh(user)

            filename_to_doc_id: dict[str, UUID] = {}
            total_chunks = 0
            for filename, content in sorted(pdf_files.items()):
                doc, _, chunk_count = ingest_document(
                    db=db,
                    user=user,
                    filename=filename,
                    content=content,
                    settings=exp_settings,
                    embedding_provider=emb,
                )
                filename_to_doc_id[filename] = doc.id
                total_chunks += chunk_count

            chunk_lookup = {str(c.id): c.content for c in db.scalars(select(DocumentChunk)).all()}

            hits: list[float] = []
            rrs: list[float] = []
            faith_scores: list[float] = []
            refusal_hits: list[float] = []
            ret_latencies: list[float] = []
            rerank_latencies: list[float] = []
            total_latencies: list[float] = []

            top_k = exp_settings.reranker_output_k

            for q in dataset.questions:
                t0 = time.perf_counter()
                resp = run_rag_query(
                    db=db,
                    user=user,
                    question=q.question,
                    settings=exp_settings,
                    rerank_override=exp.rerank_enabled,
                    embedding_provider=emb,
                    reranker=rr,
                    llm_provider=llm,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                retrieved_ids = [str(item.chunk_id) for item in resp.retrieval_details]
                contexts = [chunk_lookup[cid] for cid in retrieved_ids if cid in chunk_lookup]
                faith_scores.append(compute_faithfulness_deterministic(resp.answer, contexts))

                if q.answerable:
                    relevant_ids = resolve_relevant_chunk_ids(db, q, filename_to_doc_id)
                    hits.append(hit_at_k(retrieved_ids, relevant_ids, k=top_k))
                    rrs.append(reciprocal_rank(retrieved_ids, relevant_ids, k=top_k))
                else:
                    refusal_hits.append(1.0 if resp.status == "insufficient_context" else 0.0)

                ret_latencies.append(resp.retrieval_latency_ms)
                rerank_latencies.append(resp.reranking_latency_ms)
                total_latencies.append(resp.total_latency_ms or elapsed_ms)

        engine.dispose()

        n = len(dataset.questions) or 1
        refusal_acc = round(sum(refusal_hits) / len(refusal_hits), 4) if refusal_hits else 1.0
        return ExperimentResult(
            experiment=exp.name,
            chunk_size=exp.chunk_size,
            chunk_overlap=exp.chunk_overlap,
            rerank_enabled=exp.rerank_enabled,
            total_questions=len(dataset.questions),
            answerable_questions=len(hits),
            unanswerable_questions=len(refusal_hits),
            total_chunks=total_chunks,
            hit_rate_at_k=round(compute_hit_rate(hits), 4),
            mrr=round(compute_mrr(rrs), 4),
            faithfulness=round(sum(faith_scores) / n, 4),
            refusal_accuracy=refusal_acc,
            avg_retrieval_latency_ms=round(sum(ret_latencies) / n, 2),
            avg_reranking_latency_ms=round(sum(rerank_latencies) / n, 2),
            avg_total_latency_ms=round(sum(total_latencies) / n, 2),
            top_k=top_k,
        )


def format_markdown_report(
    results: list[ExperimentResult],
    eval_config: FaithfulnessEvaluatorConfig,
    settings: Settings,
) -> str:
    """Format experiment comparison table and methodology into Markdown."""
    lines = [
        "# DocuMind AI – Retrieval & Generation Experiment Report",
        "",
        "## Configuration",
        f"- **Questions Evaluated:** {results[0].total_questions if results else 0}",
        f"- **Embedding Provider:** `{settings.embedding_provider}` (dim={settings.embedding_dimension})",
        f"- **LLM Provider:** `{settings.llm_provider}`",
        f"- **Reranker Provider:** `{settings.reranker_provider}`",
        f"- **Faithfulness Evaluator:** `{eval_config.method}` (model=`{eval_config.model}`, temperature={eval_config.temperature})",
        f"- **Top-K Evaluated:** {results[0].top_k if results else 5}",
        "",
        "## Experiment Matrix Results",
        "",
        "| Experiment | Chunk Size | Reranking | Chunks | Hit Rate@5 | MRR | Faithfulness | Refusal Acc | Retrieval Latency (ms) | Total Latency (ms) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        rerank_label = "Enabled" if r.rerank_enabled else "Disabled"
        lines.append(
            f"| {r.experiment} | {r.chunk_size} | {rerank_label} | {r.total_chunks} | "
            f"{r.hit_rate_at_k:.4f} | {r.mrr:.4f} | {r.faithfulness:.4f} | {r.refusal_accuracy:.4f} | "
            f"{r.avg_retrieval_latency_ms:.2f} | {r.avg_total_latency_ms:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_all_experiments(
    dataset_path: Path,
    docs_dir: Path,
    output_dir: Path,
    settings: Settings | None = None,
) -> list[ExperimentResult]:
    """Run Experiments A-D on the fixed dataset and persist JSON & Markdown reports."""
    cfg = settings or Settings(
        embedding_provider="local_hash",
        embedding_dimension=384,
        llm_provider="local_extractive",
        reranker_provider="lexical",
    )
    dataset = load_evaluation_dataset(dataset_path)
    pdf_files = {p.name: p.read_bytes() for p in sorted(docs_dir.glob("*.pdf"))}
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {docs_dir}")

    results = [
        run_experiment(exp=exp, dataset=dataset, pdf_files=pdf_files, base_settings=cfg)
        for exp in DEFAULT_EXPERIMENTS
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    eval_config = FaithfulnessEvaluatorConfig()

    json_payload = {
        "evaluator": asdict(eval_config),
        "embedding_provider": cfg.embedding_provider,
        "llm_provider": cfg.llm_provider,
        "reranker_provider": cfg.reranker_provider,
        "results": [asdict(r) for r in results],
    }
    (output_dir / "experiment_results.json").write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    report_md = format_markdown_report(results, eval_config, cfg)
    (output_dir / "experiment_report.md").write_text(report_md, encoding="utf-8")
    return results
