# LedgerLens — Financial Evidence Intelligence

A local-first research application for discovering, comparing and inspecting
real financial filing evidence. This final product deliberately does not try to
be a specialized financial arithmetic solver. Existing research results and
negative experiments remain part of the reproducibility record.

## Run (Windows PowerShell)

Extract this package into the **existing** LedgerLens directory, alongside
ledger_release.py and data/evidence.sqlite. Nothing in the package overwrites
the original release, dataset, research scripts or stored benchmark artifacts.

    powershell -ExecutionPolicy Bypass -File .\Finish-LedgerLens.ps1

The launcher checks the real SQLite corpus and saved benchmark alignment,
runs the frozen release's regression tests and the final product's integration
tests, then starts the app at http://127.0.0.1:8000. These checks make no paid
API requests. Use -NoLaunch to run verification without starting the server.
Use -Port 8001 if port 8000 is occupied.

The environment is the existing project-local .venv-ledger. If dependencies
are absent, install only into that environment:

    & .\.venv-ledger\Scripts\python.exe -m pip install -r requirements-ledgerlens.txt

Hosted research uses the existing SubQ key configured in .env
(SUBQ_API_KEY, SUBQUADRATIC_API_KEY or SUBQ_KEY).
Set ALLOW_EXTERNAL_DATA=yes only after reviewing the source data rights;
the request must also explicitly authorize transmission in the UI.
Local search works with no API key and no external consent.
By default the product's HTTP client connects directly; to use a trusted
environment-configured proxy, set LEDGERLENS_TRUST_PROXY=yes (a SOCKS proxy
requires httpx[socks] in the project environment).

## Demonstration

1. Open Research workspace; choose FinRank and any available source. Choose
   a published development question when available, or write a research query.
2. Run Evidence search. Inspect a source passage. The original passage is
   retrieved from SQLite and original character offsets are highlighted.
3. With consenting hosted access, use Research answer. FinRank preserves the
   frozen Savant/Snap answer workflow and checks every returned citation's
   scope, exact text and offsets. On FinQA the product routes answer mode to
   evidence-brief mode: it extracts reported facts rather than trying to solve
   complex numerical questions. No financial arithmetic engine is exposed here.
4. Use Claim-linked brief to get individually cited facts. It uses one flat,
   validated model response and one batched same-provider grounding check.
   It discards claims with invalid citation labels and withholds claims below
   the local 0.5 advisory threshold; malformed output abstains, not repairs.
   Scores are not calibrated and accepted claims still require source review.
5. Choose Compare two source scopes. For local mode, two independent searches
   have no provider cost; for hosted mode, two independent answer/brief flows
   run. No cross-company arithmetic or unsupported synthesized comparison.
6. Export the actual response as JSON. View Evaluation for recorded benchmark
   evidence and Operations for measured local activity and provider token usage.

## Architecture and implementation mapping

- Python, FastAPI and Pydantic: validated REST contracts and async endpoints
  dispatch blocking work to a threadpool, bounded to four in-flight operations.
- SQLite FTS5/BM25 + scoped TF-IDF windows: the original frozen candidate
  retrieval pipeline in ledger_release.py (no vector store or embeddings claims).
- SubQ Snap + Savant: semantic ranking and source-grounded candidate synthesis.
  Provider protocol supports alternate implementations; a provider failure
  explicitly returns local evidence or a withheld answer, not silently a
  second model answer. Consent is enforced server-side.
- Citation verification: exact passage IDs, source scope, original offsets and
  excerpts. The UI uses textContent, not model-generated HTML.
- Operations and request cache: unique signatures, durable state, no ambiguous
  automatic retries; aggregate timings and reported token usage. Raw local
  model responses are stored in the private runtime journal, not exposed as
  monitoring endpoints. Exported research evidence should be handled privately.
- Evaluation: actual RAGAS ID-based retrieval recall/precision from existing
  run; known-gold MRR, nDCG and paired cluster intervals from frozen release;
  historical program audit, independent-model/human review when available.
- Deployment: existing local Python environment or optional Docker Compose.

The original frozen FinRank query→rank→synthesize path supports the recorded
benchmark. New claim-brief and comparison presentation are product features,
not newly benchmarked end-to-end; permitted local fallbacks do not inherit the
Snap scores. FinQA numerical results are historical, not primary product KPIs.
TF-IDF is not a dense embedding/vector database. No LangChain orchestration or
learned ranker is claimed in this product path; RAGAS is used for evaluation.

## Evaluation artifacts and independent review

Evaluation reads these existing files at runtime:
- results/ledger_release/frozen_manifest.json
- results/ledger_release/heldout_summary.json
- results/ledger_final_audit/ragas_heldout_summary.json
- results/ledger_final_audit/official_finqa_summary.json
- results/ledger_final_audit/independent_judge_summary.json (optional)
- results/ledger_final_audit/finrank_human_summary.json (optional)
- results/ledger_release/local_load_test.json

The dashboard checks the original release and DB hashes, cohort shape, retrieval
summary alignment and FinQA case count before displaying aligned results. It
does not expose benchmark references or per-case annotations to the UI. Missing
evaluation files display as unavailable, not zero and not guessed values.
The audit checks stored artifacts, not independently proven authenticity.

An independent-provider rubric evaluation is supported by the previous
ledger_final_audit.py package. If you already configured a non-SubQ endpoint
and grant permission to send published references and excerpts, run the same
launcher with the explicit optional switch:

    powershell -ExecutionPolicy Bypass -File .\Finish-LedgerLens.ps1 -IndependentReview

It invokes the existing exact-request-cached audit (at most 188 independent
calls for the previously answered FinRank cases), then starts the product.
Set INDEPENDENT_JUDGE_API_KEY, INDEPENDENT_JUDGE_BASE_URL and
INDEPENDENT_JUDGE_MODEL in .env. Do not put secrets in chat, logs or Git.
A human-reviewed CSV can be scored with -HumanScore after completing the rubric.
Neither independent judgment nor human accuracy is fabricated. Independent
review outputs apply to the frozen release, not the new brief workflow.

## Docker (optional)

Docker Compose uses the existing .env and mounts data and results read-only,
a separate writable runtime volume, and publishes only to localhost.

    docker compose -f compose.ledgerlens.yml up --build

Stop with Ctrl+C; then:

    docker compose -f compose.ledgerlens.yml down

Do not use this local research app as a publicly exposed multi-tenant or financial
advisory system. A production deployment needs authentication, authorization,
TLS, quotas, retention policy, metrics backend and operational security review.
Docker execution was not verified in the build environment.

## Deliverable verification

The package includes test_ledgerlens_product.py. It uses the real evidence
database, genuine development queries, and test-only provider doubles for
transport/validation branches; those are integration tests, not model
evaluation. No synthetic cases are added to benchmark data. API keys, real
provider calls and the user's saved benchmark artifacts were not available in
the build environment; the launcher validates the user's existing results.
Preserve the .env, original data, benchmark artifacts and all prior experiments.
Do not rerun native program experiments or edit ledger_release.py.
