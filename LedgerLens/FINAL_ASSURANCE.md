# LedgerLens final evaluation and numeric correction

Unzip into the existing LedgerLens project root. This package adds new scripts
and the unchanged MIT-licensed upstream FinQA evaluator; it does not replace
ledger_release.py, rebuild the database or change the held-out cohort.

## 1. Audit the existing held-out run (no new inference)

In the existing PowerShell project directory:

    $py = ".\.venv-ledger\Scripts\python.exe"
    & $py -m pip install sympy tqdm
    & $py .\ledger_final_audit.py --official
    & .\.venv-benchmark\Scripts\python.exe .\ledger_final_audit.py --ragas

The audit needs the untouched results/ledger_release directory, including
heldout_details.json, heldout_summary.json, frozen_manifest.json and
heldout_requests.sqlite. It verifies the source and corpus hashes. The official
audit cannot call the network: it replays the original numerical request from
the existing journal and checks exact released outputs.

The pinned upstream evaluator scores deterministic translations of the actual
accepted expressions against raw FinQA program and exe_ans annotations.
Abstentions count as wrong. This is an upstream-evaluator score on a fixed
128-question subset, not a full native FinQA leaderboard submission. Literal
token spellings and explicit percent normalization may affect symbolic matches.
RAGAS IDBasedContextRecall and IDBasedContextPrecision are actual framework
metrics on both retrieval arms, with known reference passage IDs. They are not
independent semantic answer judgments.

## 2. Correct numeric generation on development cases

    & $py .\ledger_finqa_native_dev.py
    & $py .\ledger_finqa_native_dev.py --run --workers 4

The first command is local preflight; the second makes at most 64 Savant requests
with exact cache and durable journal. It uses the same 64 prior Snap development
cases in results/subq_phase3/finqa_answer_details.json. The new model receives
only the original financial source page (text and table) and question, plus
training-derived constant vocabulary. No reference answer, gold program, gold
passage identities or retrieved-gold fields are sent. It emits a single native
FinQA program rather than independently generating an answer. Programs are
source-checked, executed by the official evaluator, and compared against the
translated prior baseline on identical cases. The difference also includes
using the full scoped page instead of top-5 passages; no individual-component
causal claim is warranted. Failed generations remain failures. The development
candidate is not yet the released application.

## 3. Independent semantic review (optional external inference)

Set these in the existing .env, using a genuinely different provider:

    INDEPENDENT_JUDGE_API_KEY=...
    INDEPENDENT_JUDGE_BASE_URL=...
    INDEPENDENT_JUDGE_MODEL=...

The URL must be the provider's OpenAI-compatible API base (not the full
/chat/completions path). Existing OPENAI_API_KEY and OPENAI_MODEL can also be
used when the base is the default OpenAI endpoint. Do not enter secrets in chat.
Only run with permission to transmit the published answers and source excerpts
to this provider:

    & $py .\ledger_final_audit.py --independent --allow-external-reference --workers 4

Maximum 188 calls for the existing 94 answered FinRank cases. Exact caching
prevents rerunning completed requests. Grounding reviewers never see the
reference answer; reference reviewers never see the evidence. Report separate
binary verdicts, valid denominators, and model name. This is a second-provider
LLM evaluation, not proof of calibrated human accuracy.

## 4. Human review (no new inference)

The official audit creates results/ledger_final_audit/finrank_human_review.csv.
Open it in Excel; review each answered case against the cited evidence and
published reference. Fill the three 0/1 fields. Record why the answer is wrong
or incomplete. Do not fill labels with automatic Snap values.

    & $py .\ledger_final_audit.py --human-score

Reports human rubric results, strict all-case grounded + complete + consistent
rate, and agreement with the independent judge if those judgments exist.
A second human reviewer would be needed for inter-rater reliability.

## Outputs

- results/ledger_final_audit/official_finqa_summary.json
- results/ledger_final_audit/official_finqa_cases.json
- results/ledger_final_audit/ragas_heldout_summary.json
- results/ledger_final_audit/independent_judge_summary.json (if run)
- results/ledger_final_audit/finrank_human_summary.json (if completed)
- results/ledger_finqa_native_dev/summary.json (if completed)

Never change the old held-out protocol after seeing its results. Promote a new
numeric workflow only after development comparison; freeze a new release and
evaluate on previously unexposed FinQA test cases. The prior 128 are regression
cases, not a fresh unseen test. No score from a local oracle smoke check
represents model accuracy.
