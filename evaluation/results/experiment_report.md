# DocuMind AI – Retrieval & Generation Experiment Report

## Configuration
- **Questions Evaluated:** 48
- **Embedding Provider:** `local_hash` (dim=384)
- **LLM Provider:** `local_extractive`
- **Reranker Provider:** `lexical`
- **Faithfulness Evaluator:** `deterministic_claim_support` (model=`n/a`, temperature=0.0)
- **Top-K Evaluated:** 5

## Experiment Matrix Results

| Experiment | Chunk Size | Reranking | Chunks | Hit Rate@5 | MRR | Faithfulness | Refusal Acc | Retrieval Latency (ms) | Total Latency (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| A | 256 | Disabled | 13 | 1.0000 | 0.9407 | 1.0000 | 1.0000 | 11.36 | 16.04 |
| B | 256 | Enabled | 13 | 1.0000 | 0.9667 | 1.0000 | 1.0000 | 10.34 | 15.59 |
| C | 512 | Disabled | 12 | 1.0000 | 0.9444 | 1.0000 | 1.0000 | 7.80 | 10.62 |
| D | 512 | Enabled | 12 | 1.0000 | 0.9667 | 1.0000 | 1.0000 | 6.02 | 9.13 |
