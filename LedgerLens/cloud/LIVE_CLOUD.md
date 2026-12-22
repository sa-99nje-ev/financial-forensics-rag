# LedgerLens real cloud deployment

## Real services
Render hosts the authenticated FastAPI application on a Docker container.
Supabase private S3-compatible Storage stores the compressed evidence snapshot,
verified historical aggregate benchmark report and hash manifest. Boto3 downloads
and verifies the bundle at each boot. Upstash Redis provides a TLS cache shared
across restarts, with a 600-second TTL, content-addressed namespace, and local
retrieval fallback on failure. This is not actual Amazon infrastructure.
Existing Moto and Bedrock SDK contract tests are unchanged.

## First: make a private Supabase bucket
Create a Free project dedicated to LedgerLens. Storage > Buckets > New bucket:
`ledgerlens-private`, **Private** (Public off). Under Storage > Configuration > S3,
enable S3 protocol if needed, generate server-side S3 access keys, and copy the
exact endpoint, region, access key and secret key. These keys bypass RLS; do not
use an existing sensitive project or expose the keys to browser clients.

Upstash: create a free Redis database. Copy its TCP TLS connection URL
(`rediss://default:...@...upstash.io:6379`, use exactly the shown port).
Do NOT use the REST URL or REST token variable in its place.

See cloud/live.env.example. Add just these entries to the existing local .env
using VS Code; do not replace existing SubQ settings. Set LEDGER_DEMO_PASSWORD
to a random 32-byte token (generate locally using Python secrets.token_urlsafe(32)).
After reviewing FinQA MIT and FinRank CC BY-NC 4.0 terms, explicitly set
LEDGER_CLOUD_UPLOAD_APPROVED=yes only if you authorize transferring private,
noncommercial evidence to those cloud providers. No raw question-answer files
or test/train questions are uploaded. The snapshot retains all source evidence,
IDs and FTS, development questions without answers or gold labels, and cleans
FinRank record/role metadata. Original dataset and frozen release are unchanged.
The snapshot hash differs by design. Benchmark metrics remain historical.

## Local publication (PowerShell, in LedgerLens)
    $py = ".\.venv-ledger\Scripts\python.exe"
    if (!(Test-Path $py)) { $py = ".\.venv\Scripts\python.exe" }
    if (!(Test-Path $py)) { throw "Set py to your existing LedgerLens interpreter" }
    & $py -m pip install "boto3>=1.36,<2" "redis>=5,<7"
    & $py .\cloud\real_cloud.py publish

The existing aggregate reports must all be present and original frozen alignment
verified. Publication fails closed if missing. The returned deployment_id is the
SHA-256 of the manifest; copy it into LEDGER_DEPLOY_ID in .env. The upload
explicitly verifies each object's bytes via Boto3. The manifest is published
last. This single-writer, content-addressed workflow does not claim AWS S3
versioning or conditional-write support on Supabase.

## Commit code only
    git add -- cloud/real_cloud.py cloud/hosted_api.py cloud/LIVE_CLOUD.md cloud/live.env.example requirements-cloud.txt Dockerfile.cloud Dockerfile.cloud.dockerignore
    git diff --cached --stat
    git diff --cached --check
    git commit -m "Deploy LedgerLens with cloud object storage and managed Redis"
    git push -u origin HEAD

Review staged files first and do not stage .env, corpus, credentials or runtime
outputs. Confirm your .gitattributes preserves the exact frozen ledger_release.py
bytes (previous project verification fixed this). Choose the pushed branch in
Render. Do not force push or merge unrelated work.

## Render dashboard
Create New > Web Service; select the financial-forensics-rag repo and branch
you just pushed. Instance Type Free, Language Docker, Root Directory LedgerLens
(if the source files are at repo root, leave Root Directory blank). Dockerfile
Path ./Dockerfile.cloud, Docker Build Context Directory ., Health Check Path
/healthz. Leave Docker Command blank. Choose a region near the Redis/storage
regions where available. Add the following environment variables ONLY, copying
values from your local .env:
LEDGER_S3_ENDPOINT, LEDGER_S3_REGION, LEDGER_S3_ACCESS_KEY,
LEDGER_S3_SECRET_KEY, LEDGER_S3_BUCKET, LEDGER_REDIS_URL,
LEDGER_DEMO_PASSWORD, LEDGER_DEPLOY_ID, LEDGER_CLOUD_LIVE=no.
Render supplies PORT and RENDER_EXTERNAL_HOSTNAME. Do not add SubQ/NVIDIA
credentials for the zero-inference demo. Deploy.

Open the HTTPS onrender.com URL. Basic authentication username ledger,
password LEDGER_DEMO_PASSWORD, applies to all app routes except /healthz.
The existing UI supports search and source inspection; the Evaluation tab
shows integrity-verified historical metrics. /api/cloud/status exposes the
deployment ID, storage validation and Redis connectivity. /docs is authenticated.

## Actual remote verification
    & $py .\cloud\real_cloud.py verify --url "https://YOUR-SERVICE.onrender.com"

Runs 5 real dev questions per dataset. For each: evict only its exact cache key,
perform a miss and hit, assert identical results, and verify retrieved passage
IDs, text, source metadata and offsets against the original local retrieval.
Reports median HTTPS/backend latency and counts with no LLM calls.
Output: cloud/runtime/live_cloud_verification.json. Cold misses may include
TF-IDF construction; network overhead means warm requests may not be faster.
The test requires a real Render URL and actual Supabase/Upstash integration.

Optional hosted LLM: after validating real data consent, set
LEDGER_CLOUD_LIVE=yes, ALLOW_EXTERNAL_DATA=yes and SUBQ_API_KEY in Render's
server-side environment. Requests additionally need explicit consent in the UI.
This enables the original RAG generation logic behind the demo password.
Do not share access; API credit usage is possible. Default remains off.

Free Render sleeps after inactivity, filesystem is ephemeral, and its memory
limit is 512 MB; cold start re-fetches storage. One worker, one concurrent
retrieval and one cached company TF-IDF index limit memory. Local smoke testing
does not guarantee hosting resource limits. This is an interview demonstration,
not a production deployment. Supabase free projects may pause if inactive.
Keep your original local data. Cloud Redis includes source excerpts in its
private cache, so authorize this too before deployment. No sensitive data is
intended for this demo. No cloud benchmark result is asserted before remote
verification actually succeeds.
