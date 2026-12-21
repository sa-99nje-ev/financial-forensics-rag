# LedgerLens | Real financial evidence

A local analyst workbench for financial evidence search and hosted LLM extraction with deterministic citation and arithmetic verification. It includes a prepared SQLite database of genuine upstream financial benchmark material. No demo answers, synthetic documents, fixed question patterns or local generative model are used.

## Start on Windows

Install Python 3.12 and extract the archive. In PowerShell inside the extracted folder:

    powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1

Open http://127.0.0.1:8000. Search is local and requires no API key, GPU or Docker. The launcher installs dependencies and runs real corpus integrity checks. Choose FinRank or FinQA, select a source scope, then type a question or select a published benchmark question. The catalog is read from the source database, never hardcoded. You can search before enabling generation. The benchmark question chooser sets the appropriate source scope automatically.

## Hosted generation

Copy .env.example to .env and set your Groq API key and model. Or set FIN_PROVIDER=openai, OPENAI_API_KEY and OPENAI_MODEL to a structured-output-capable model available in your account. Set ALLOW_EXTERNAL_DATA=yes only after reviewing source rights and hosted provider terms. Restart the application and check the consent box before clicking Check answer. The server transmits retrieved evidence and the question; it does not send gold labels or reference answers.

The original reliable Groq client handles schema validation, provider errors and rate limits. The OpenAI adapter uses LangChain structured output. Both return a FinancialPlan. A restricted Decimal expression evaluator verifies values, quotes, periods and compatible units. It conservatively abstains when facts or units are ambiguous. Qualitative questions return cited evidence for human review. FinQA often requires more complex table reasoning than this verifier supports; numerical accuracy requires actual hosted evaluation. No investment advice or guarantee of correctness is provided.

## Real data

| Source | Questions | Scope | Searchable evidence |
|---|---:|---|---:|
| FinRank | 1,185 | 22 annotated tickers, plus an unknown-source bucket | 5,241 ticker-scoped passage rows (5,230 unique upstream texts) |
| FinQA | 8,281 | 2,789 exact report-excerpt scopes | 86,421 text and table rows |
| Total | 9,466 | Separate datasets | 91,662 evidence records |

FinRank: [Mansouri et al., FinRank](https://github.com/datanxt/FinRank), CC BY-NC 4.0, revision 916dc27e77b90e294ea1b3a2cc5b0abcf07392d1. This distribution transforms records into a scoped SQLite corpus, pools exact texts per ticker, and preserves source aliases. Noncommercial use only for FinRank material. [License](https://creativecommons.org/licenses/by-nc/4.0/). It contains curated filing extracts, not full filings.

FinQA: [Chen et al., FinQA](https://github.com/czyssrs/FinQA), MIT, revision 0f16e2867befa6840783e58be38c9efb9229d742. We pool exact report excerpts and transform source table rows into label/header/value lines, preserving raw source cell strings. Full source licenses are in provenance/. Benchmark labels are stored separately from the FTS index. Both datasets have train/dev/test questions; no model is trained. Source-level scope is supplied by the benchmark, not predicted from the question.

The prepared database ships in data/evidence.sqlite. The manifest in data/evidence.json provides source hashes, counts and split audit. To rebuild from the exact upstream releases run:

    .\.venv-ledger\Scripts\python.exe -m src.datasets

This downloads approximately 110 MB of source files and rebuilds the evidence database. Raw sources stay local and are excluded from the delivered archive. Real labels are used solely for evaluation and question selection.

## Optional hybrid retrieval

The default lexical strategy uses SQLite FTS5 BM25 with an indexed source-scope filter. The optional dense strategy builds a Qdrant index over the same corpus using BGE embeddings, reciprocal rank fusion and a BGE cross-encoder. This requires downloads, substantial time and disk space (especially for 91k passages). It does not call any hosted LLM during indexing.

    docker compose up -d
    .\.venv-ledger\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv-ledger\Scripts\python.exe -m src.dense
    powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 hybrid

The Qdrant index is named using the corpus manifest and validated for full point count. Scope filters prevent mixing unrelated issuers/report excerpts. The embedding and reranking models are local encoders, not Ollama. The optional hybrid path was not run in the packaging environment.

## Evaluate on real data

    .\.venv-ledger\Scripts\python.exe evaluate.py

This evaluates 118 eligible FinRank test questions and 1,147 FinQA test questions with source scope supplied. Known-gold recall, MRR and nDCG compare retrieved evidence to published annotations. Some unjudged passages may also be relevant. The actual lexical evaluation report is in provenance/verified_retrieval.json. Pass --hybrid after building the dense index to measure the hybrid variant under the same protocol. Historical original research results remain in FINRANK_EVALUATION.md and RESEARCH.md; they have a different retrieval scope.

Hosted answer evaluation is separate and may incur costs. After configuring a provider and consent:

    .\.venv-ledger\Scripts\python.exe evaluate_answers.py --max-requests 30 --allow-external-data

It reports displayed numeric match, checked answer rate and known-gold citation recall on actual FinQA test records with plain numeric or percent labels. It is not official FinQA program execution accuracy or semantic entailment. A request cap limits the number of examples, while provider-side retries may cause more HTTP requests. Hosted results are not precomputed or claimed.

## API and operational limits

FastAPI provides /search, /ask, /questions, /scopes, /health, /metrics and /docs. Pydantic validates inputs, SQL parameters protect database queries, a thread pool handles blocking work and a process-local semaphore bounds model concurrency. SQLite logs aggregated request outcome/count/mean latency without storing user question text. Bind to loopback; this is a single-user application without authentication. The prepared database is read-only during normal serving. The original research CLI and tests remain available for reproducibility.
