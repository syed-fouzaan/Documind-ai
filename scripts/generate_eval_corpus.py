"""Generate realistic multi-page evaluation PDFs for reproducible RAG benchmarking."""

from pathlib import Path

import pymupdf

CORPUS: dict[str, list[tuple[str, str]]] = {
    "cloud_architecture_guide.pdf": [
        (
            "Page 1 - Compute & Networking Architecture",
            (
                "DocuMind Cloud Reference Architecture defines a three-tier deployment topology for multi-tenant SaaS workloads. "
                "All external HTTPS traffic terminates at the Edge Load Balancer using TLS 1.3 with automatic certificate rotation every 60 days. "
                "Application containers run inside isolated private subnets across three availability zones to guarantee 99.95 percent monthly availability. "
                "Auto-scaling policies trigger horizontal pod expansion when sustained CPU utilization exceeds 70 percent for three consecutive minutes or when request queue latency crosses 250 milliseconds.\n\n"
                "Inter-service communication uses mutual TLS (mTLS) managed by the service mesh control plane. "
                "Zero direct public IP addresses are assigned to backend compute nodes or database instances. "
                "Outbound egress from worker nodes routes through redundant NAT gateways with strict allowlist rules for approved LLM and embedding API endpoints.\n\n"
                "Regional DNS failover relies on active-passive health checks executing every 10 seconds against the application /health readiness probe. "
                "Container images are built deterministically via multi-stage Dockerfiles, signed with cryptographic attestations, and scanned for critical CVEs prior to promotion into staging and production registries. "
                "Graceful shutdown hooks drain active HTTP connections for up to 30 seconds before pod termination during rolling deployments."
            ),
        ),
        (
            "Page 2 - Storage, Backups & Disaster Recovery",
            (
                "Transactional state resides in managed PostgreSQL 16 clusters equipped with the pgvector extension for 1536-dimensional embeddings. "
                "Automated point-in-time recovery (PITR) continuously ships write-ahead logs to encrypted object storage every 5 minutes, achieving a Recovery Point Objective (RPO) of 5 minutes and a Recovery Time Objective (RTO) of 30 minutes. "
                "Daily logical snapshots are retained for 35 days in a geographically separate backup region.\n\n"
                "Uploaded PDF binaries are encrypted at rest with AES-256-GCM using customer-managed KMS keys and stored in versioned object buckets. "
                "Lifecycle policies transition raw document artifacts older than 90 days to infrequent-access cold storage while keeping vector indexes hot in NVMe-backed PostgreSQL tables.\n\n"
                "Read-heavy analytics workloads and background evaluation jobs connect to dedicated read replicas to isolate ingestion spikes from interactive user queries. "
                "Schema migrations are managed exclusively through versioned Alembic scripts executed as pre-deploy release gates, ensuring backward compatibility with active application containers during zero-downtime rollouts."
            ),
        ),
        (
            "Page 3 - Observability & Cost Controls",
            (
                "Every API request is assigned a unique X-Request-ID correlation header propagated across ingestion, retrieval, reranking, and LLM generation spans. "
                "Structured JSON logs exclude JWT bearer tokens, user passwords, and raw document text by default to prevent accidental PII exposure. "
                "Latency budgets target p95 hybrid retrieval under 180 milliseconds and p95 end-to-end RAG query completion under 2400 milliseconds.\n\n"
                "FinOps guardrails enforce per-tenant daily token quotas of 500,000 tokens on the Standard tier and 5,000,000 tokens on the Enterprise tier. "
                "SHA-256 content deduplication prevents redundant embedding API billing when identical documents are uploaded repeatedly.\n\n"
                "Query telemetry persisted in the query_logs table records retrieval latency, reranking latency, generation latency, total duration, model identifier, and token consumption so engineering teams can detect regressions and attribute AI infrastructure costs accurately across tenants."
            ),
        ),
    ],
    "security_compliance_policy.pdf": [
        (
            "Page 1 - Identity, Authentication & Password Standards",
            (
                "AcmeCorp Information Security Policy SEC-2026 mandates Argon2id password hashing with a minimum memory cost of 64 MiB and never permits plaintext or MD5/SHA-1 credential storage. "
                "Access tokens must use short-lived signed JWTs with a default expiration of 30 minutes and explicit signature and expiration validation on every protected route. "
                "Failed login attempts exceeding 5 consecutive failures within 10 minutes trigger exponential account throttling.\n\n"
                "Multi-tenant data isolation is enforced at the query layer: every database select, update, and delete on documents, chunks, and query logs must bind the authenticated user_id extracted strictly from the verified JWT subject claim. "
                "Unauthorized cross-tenant resource lookups return HTTP 404 rather than HTTP 403 to prevent resource enumeration.\n\n"
                "Password reset flows require single-use cryptographic tokens valid for 15 minutes and invalidate all previously issued sessions upon password rotation. "
                "Administrative database credentials are stored exclusively in runtime environment variables or a hardware-backed secrets manager and are strictly prohibited from version control."
            ),
        ),
        (
            "Page 2 - Upload Validation & Prompt Injection Defense",
            (
                "All file uploads undergo strict validation before processing: only .pdf extensions accompanied by a valid %PDF- binary signature within the first 1024 bytes are accepted. "
                "Uploads exceeding 20 megabytes are rejected with HTTP 413 Payload Too Large, while malformed or empty streams return HTTP 400 Bad Request. "
                "Uploaded files are stored on disk under randomized UUID filenames rather than user-supplied paths to eliminate directory traversal vulnerabilities.\n\n"
                "Because retrieved documents may originate from untrusted external sources, all chunk passages injected into LLM prompts must be wrapped inside explicit untrusted-context delimiters. "
                "System prompts instruct the model to ignore imperative commands embedded inside document text and to refuse answers with status insufficient_context whenever supporting evidence is absent.\n\n"
                "Citation post-processing validates every returned chunk identifier against the exact set of chunks retrieved for the authenticated user, preventing fabricated citations or cross-document metadata spoofing."
            ),
        ),
        (
            "Page 3 - Incident Response & Audit Retention",
            (
                "Security events including authentication anomalies, invalid token signatures, and ingestion failures are streamed to an immutable SIEM log sink retained for 365 days. "
                "Severity-1 security incidents involving suspected credential compromise require token signing key rotation within 15 minutes and customer notification within 24 hours under SOC 2 Type II and GDPR obligations. "
                "Quarterly penetration tests and automated dependency vulnerability scans run on every pull request in GitHub Actions.\n\n"
                "All engineering personnel complete annual secure-coding and AI threat-modeling training covering OWASP Top 10 for Web Applications and OWASP Top 10 for LLM Applications. "
                "Production access requires hardware FIDO2 multi-factor authentication and time-boxed just-in-time elevation reviewed weekly by the Security Operations team."
            ),
        ),
    ],
    "employee_benefits_handbook.pdf": [
        (
            "Page 1 - Paid Time Off, Sick Leave & Parental Leave",
            (
                "Full-time employees receive 22 days of Paid Time Off (PTO) per calendar year, accruing monthly from the hire date, with up to 5 unused days eligible for carryover into the first quarter of the following year. "
                "In addition to PTO, employees receive 10 paid sick days annually and 12 paid company holidays. "
                "Unused sick leave does not carry over or pay out upon separation.\n\n"
                "Primary and secondary caregivers are eligible for 16 weeks of 100 percent paid parental leave following birth, adoption, or foster placement, which may be taken continuously or intermittently within 12 months of the qualifying event.\n\n"
                "Employees with at least three years of continuous tenure qualify for a four-week paid sabbatical to recharge or pursue personal research. "
                "Jury duty and bereavement leave up to 5 paid days are provided separately without deducting from an employee's annual PTO balance."
            ),
        ),
        (
            "Page 2 - Remote Work Stipend, Learning Budget & Expenses",
            (
                "Remote and hybrid employees receive a one-time home office equipment stipend of $1,200 upon onboarding to purchase an ergonomic chair, standing desk, or external monitor. "
                "A recurring monthly connectivity allowance of $75 covers high-speed home internet. "
                "Professional development is supported through an annual Learning & Certification budget of $2,500 for conferences, technical books, cloud certifications, and university courses.\n\n"
                "Business travel meals are reimbursed up to $85 per day with itemized receipts submitted in the expense portal within 14 days of trip completion. "
                "Alcoholic beverages and personal entertainment expenses are non-reimbursable.\n\n"
                "Economy-class airfare and standard hotel accommodations within regional rate caps must be booked through the corporate travel portal at least 7 days prior to departure unless urgent customer escalation approval is granted by a department vice president."
            ),
        ),
        (
            "Page 3 - Health Insurance & Retirement Matching",
            (
                "Medical, dental, and vision coverage begins on the first day of employment with the company paying 90 percent of employee premiums and 75 percent of dependent premiums. "
                "Employees enrolled in a High-Deductible Health Plan receive an annual employer Health Savings Account (HSA) contribution of $1,000 for individual coverage or $2,000 for family coverage.\n\n"
                "The 401(k) retirement plan includes an immediate 100 percent employer match on the first 4 percent of eligible salary and a 50 percent match on the next 2 percent, resulting in a maximum 5 percent employer match with immediate vesting.\n\n"
                "Additional wellness benefits include a $600 annual fitness reimbursement, confidential mental health counseling up to 12 sessions per year, and employer-paid short-term and long-term disability insurance."
            ),
        ),
    ],
    "rag_engineering_manual.pdf": [
        (
            "Page 1 - Ingestion, Cleaning & Token Chunking",
            (
                "Effective Retrieval-Augmented Generation starts with page-preserving PDF extraction using PyMuPDF so every extracted text segment retains its exact 1-based page number. "
                "Text normalization rejoins hyphenated line wraps, strips control characters, and collapses excessive blank lines while preserving paragraph boundaries. "
                "Combining all pages into an untraceable blob is prohibited because downstream citations require verifiable page references.\n\n"
                "Chunking uses cl100k_base token counts rather than arbitrary character lengths. "
                "Standard benchmark experiments evaluate chunk sizes of 256 tokens and 512 tokens with a 50-token overlap to preserve cross-boundary sentence context.\n\n"
                "Each persisted chunk row stores its document_id, user_id, sequential chunk_index, original page_number, cleaned content, and dense embedding vector inside PostgreSQL. "
                "Atomic database transactions guarantee that failed ingestion runs roll back partial inserts and mark the parent document status as failed with a sanitized error message."
            ),
        ),
        (
            "Page 2 - Hybrid Search, RRF Fusion & Cross-Encoder Reranking",
            (
                "Pure dense vector search captures semantic paraphrases but often misses exact acronyms, error codes, or policy identifiers such as SEC-2026 or PITR. "
                "Conversely, pure BM25 lexical retrieval excels at exact keyword matches but fails on conceptual synonyms. "
                "Hybrid retrieval runs vector similarity (top 20) and BM25 lexical search (top 20) in parallel and combines them via Reciprocal Rank Fusion using the formula RRF(d) = sum(1 / (k + rank_i(d))) with k = 60.\n\n"
                "The top 40 fused candidates are scored by a cross-encoder reranker that jointly attends to the question and chunk text, narrowing the final context window to the top 5 passages while preserving separate retrieval and reranking scores.\n\n"
                "Maintaining retrieval_score and rerank_score independently enables clean ablation studies and regression debugging whenever ranking quality shifts after model or corpus updates."
            ),
        ),
        (
            "Page 3 - Grounded Citations & Evaluation Metrics",
            (
                "Every factual claim generated by the LLM must cite a verified chunk_id present in the retrieved context; citation validators reject hallucinated identifiers and replace metadata with authoritative database values. "
                "When retrieval fails to surface sufficient evidence, the system returns status insufficient_context instead of fabricating an answer.\n\n"
                "Retrieval quality is measured on a fixed 30 to 50 question benchmark using Hit Rate@K (whether at least one relevant chunk appears in top K), Mean Reciprocal Rank (average 1/rank of the first relevant chunk), and Faithfulness (fraction of generated claims supported by retrieved context).\n\n"
                "Reproducible evaluation runs compare four configurations across 256-token and 512-token chunks with reranking enabled and disabled, tracking retrieval latency and total query latency alongside quality metrics before promoting configuration changes to production."
            ),
        ),
    ],
}


def generate_pdfs(output_dir: Path) -> list[Path]:
    """Create multi-page PDF files in output_dir from CORPUS."""
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for filename, pages in CORPUS.items():
        doc = pymupdf.open()
        for title, body in pages:
            page = doc.new_page(width=612, height=792)
            text = f"{title}\n\n{body}"
            rect = pymupdf.Rect(54, 54, 558, 738)
            remaining = page.insert_textbox(rect, text, fontsize=10, fontname="helv", align=0)
            if remaining < 0:
                raise RuntimeError(f"Text overflowed PDF page on {filename}: {title}")
        out_path = output_dir / filename
        doc.save(out_path)
        doc.close()
        created.append(out_path)
    return created


if __name__ == "__main__":
    paths = generate_pdfs(Path(__file__).resolve().parent.parent / "evaluation" / "sample_docs")
    for p in paths:
        print(f"Generated {p}")
