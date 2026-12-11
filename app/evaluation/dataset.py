"""Evaluation dataset loader and schema validation."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class EvaluationQuestion(BaseModel):
    """Single ground-truth question entry in the evaluation dataset."""

    id: str
    question: str
    reference_answer: str
    expected_document: str
    expected_document_id: str | None = None
    expected_page: int | None = None
    expected_evidence: str = ""
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    category: Literal["factual", "paraphrase", "multi_hop", "unanswerable"] = "factual"
    answerable: bool = True


class EvaluationDataset(BaseModel):
    """Collection of 30-50 evaluation questions plus source document metadata."""

    name: str = "documind-eval-v2"
    description: str = ""
    questions: list[EvaluationQuestion]


def load_evaluation_dataset(path: Path) -> EvaluationDataset:
    """Load and validate an evaluation dataset JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return EvaluationDataset(questions=[EvaluationQuestion.model_validate(item) for item in raw])
    return EvaluationDataset.model_validate(raw)
