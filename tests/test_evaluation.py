"""Evaluation framework unit and reproducibility tests."""

from pathlib import Path

from app.core.config import Settings
from app.evaluation.dataset import load_evaluation_dataset
from app.evaluation.metrics import (
    compute_faithfulness_deterministic,
    compute_hit_rate,
    compute_mrr,
    hit_at_k,
    reciprocal_rank,
)
from app.evaluation.runner import DEFAULT_EXPERIMENTS, run_experiment
from app.services.generation import INSUFFICIENT_CONTEXT_ANSWER
from tests.conftest import make_pdf_bytes


def test_evaluation_dataset_has_30_to_50_questions() -> None:
    dataset_path = Path(__file__).resolve().parent.parent / "evaluation" / "questions.json"
    dataset = load_evaluation_dataset(dataset_path)
    assert 30 <= len(dataset.questions) <= 50
    for q in dataset.questions:
        assert q.question.strip()
        assert q.reference_answer.strip()
        assert q.expected_document.endswith(".pdf")


def test_retrieval_and_faithfulness_metrics() -> None:
    rel = {"c2", "c5"}
    assert hit_at_k(["c1", "c2", "c3"], rel, k=3) == 1.0
    assert hit_at_k(["c1", "c3", "c4"], rel, k=3) == 0.0

    assert reciprocal_rank(["c2", "c1"], rel) == 1.0
    assert reciprocal_rank(["c1", "c2", "c5"], rel) == 0.5
    assert reciprocal_rank(["c1", "c3"], rel) == 0.0

    assert compute_hit_rate([1.0, 0.0, 1.0, 1.0]) == 0.75
    assert compute_mrr([1.0, 0.5, 0.0]) == 0.5

    contexts = ["PostgreSQL PITR ships WAL every 5 minutes and achieves 5-minute RPO."]
    assert compute_faithfulness_deterministic("PostgreSQL PITR achieves 5-minute RPO.", contexts) == 1.0
    assert compute_faithfulness_deterministic("Quantum teleportation powers the database.", contexts) == 0.0
    assert compute_faithfulness_deterministic(INSUFFICIENT_CONTEXT_ANSWER, contexts) == 1.0


def test_experiment_runner_produces_comparable_metrics() -> None:
    dataset_path = Path(__file__).resolve().parent.parent / "evaluation" / "questions.json"
    full_dataset = load_evaluation_dataset(dataset_path)
    subset = full_dataset.model_copy(update={"questions": full_dataset.questions[:3]})

    pdf_files = {
        "cloud_architecture_guide.pdf": make_pdf_bytes(
            [
                "All external HTTPS traffic terminates at the Edge Load Balancer using TLS 1.3 with automatic certificate rotation every 60 days. "
                "Application containers run inside isolated private subnets across three availability zones to guarantee 99.95 percent monthly availability. "
                "Auto-scaling policies trigger horizontal pod expansion when sustained CPU utilization exceeds 70 percent for three consecutive minutes."
            ]
        )
    }
    cfg = Settings(
        embedding_provider="local_hash",
        embedding_dimension=384,
        llm_provider="local_extractive",
        reranker_provider="lexical",
    )
    res_a = run_experiment(DEFAULT_EXPERIMENTS[0], subset, pdf_files, cfg)
    res_b = run_experiment(DEFAULT_EXPERIMENTS[1], subset, pdf_files, cfg)
    assert res_a.total_questions == 3
    assert res_b.total_questions == 3
    assert 0.0 <= res_a.hit_rate_at_k <= 1.0
    assert 0.0 <= res_b.mrr <= 1.0
