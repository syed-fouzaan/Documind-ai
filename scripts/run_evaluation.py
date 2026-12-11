"""CLI entrypoint to run the 4-experiment DocuMind AI evaluation suite."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import Settings  # noqa: E402
from app.evaluation.metrics import FaithfulnessEvaluatorConfig  # noqa: E402
from app.evaluation.runner import format_markdown_report, run_all_experiments  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DocuMind AI RAG evaluation experiments (A-D).")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "questions.json",
        help="Path to evaluation questions JSON file.",
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "sample_docs",
        help="Directory containing evaluation PDF documents.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "results",
        help="Directory to write JSON and Markdown results.",
    )
    args = parser.parse_args()

    cfg = Settings(
        embedding_provider="local_hash",
        embedding_dimension=384,
        llm_provider="local_extractive",
        reranker_provider="lexical",
    )
    results = run_all_experiments(
        dataset_path=args.dataset,
        docs_dir=args.docs_dir,
        output_dir=args.output_dir,
        settings=cfg,
    )
    print(format_markdown_report(results, FaithfulnessEvaluatorConfig(), cfg))


if __name__ == "__main__":
    main()
