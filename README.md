# LedgerLens — Financial Evidence Intelligence

An evidence-grounded Retrieval-Augmented Generation (RAG)
platform for financial document research and source-linked
question answering.

## Features

- Financial evidence discovery across 91,662 real passages.
- Scoped BM25 retrieval and semantic LLM reranking.
- Source-linked answers and claim-level citation verification.
- Financial document and evidence comparison.
- FastAPI REST endpoints with validated request contracts.
- Persistent request caching and provider failure handling.
- Independent multi-model evaluation.
- Interactive research and evaluation dashboard.
- Docker-based deployment.

## Architecture

Question → Scoped Retrieval → Semantic Reranking
→ LLM Synthesis → Citation Validation → Evidence-linked Answer

## Held-out retrieval evaluation

| Benchmark | BM25 | LedgerLens |
|---|---:|---:|
| FinRank Recall@8 | 52.61% | 65.61% |
| FinRank nDCG@8 | 35.75% | 47.79% |
| FinQA Recall@5 | 76.81% | 91.26% |
| FinQA nDCG@5 | 70.64% | 90.76% |

## Independent evaluation

Both evaluators processed the complete 118-question FinRank
cohort. Grounding was evaluated on all 94 generated answers.

| Metric | Inkling | Qwen4 |
|---|---:|---:|
| Evidence grounding | 94.68% | 95.74% |
| Reference completeness | 52.13% | 59.57% |
| No material contradiction | 81.91% | 91.49% |

- Inter-model grounding agreement: 98.94%.
- Grounding Cohen's kappa: 0.8834.
- Held-out retrieval benchmark cases: 246.
- Automated application tests: 19 passed.
- RAGAS ID-based retrieval evaluation completed.

Grounding represents independent LLM rubric judgments,
not human-verified overall answer accuracy.

## Technology stack

Python, FastAPI, Pydantic, SQLite, TF-IDF, BM25,
SubQ Savant, SubQ Snap, NVIDIA-hosted LLMs, RAGAS and Docker.

## Getting started

    cd LedgerLens
    python -m venv .venv-ledger
    .\.venv-ledger\Scripts\python.exe -m pip install -r requirements-ledgerlens.txt

Review the dataset licences before downloading the pinned
FinRank and FinQA releases and building the local database:

    .\.venv-ledger\Scripts\python.exe -m src.datasets

Launch the application:

    .\.venv-ledger\Scripts\python.exe -m uvicorn ledgerlens_product:create_app --factory --host 127.0.0.1 --port 8000

Local retrieval requires no API credentials. Hosted synthesis
requires configured credentials and explicit data consent.

## Evaluation evidence

Aggregate benchmark reports and dataset licences are available
in LedgerLens/provenance/.

The original frozen runtime artifacts are required to reproduce
the exact historical audit and populate the evaluation dashboard.
Raw datasets, API credentials and private request journals
are excluded from version control.

## Purpose

A reproducibly evaluated financial research and evidence
intelligence application.
