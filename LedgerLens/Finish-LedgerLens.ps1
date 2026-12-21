[CmdletBinding()]
param(
    [switch]$NoLaunch,
    [switch]$IndependentReview,
    [switch]$HumanScore,
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv-ledger\Scripts\python.exe"
if (!(Test-Path $py)) {
    throw "Existing .venv-ledger is required. Use the project-local environment; do not use another project."
}
function Invoke-Python {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "Python command failed ($LASTEXITCODE): $($args -join ' ')" }
}
if (!(Test-Path ".\data\evidence.sqlite") -or !(Test-Path ".\ledger_release.py")) {
    throw "Extract the package into the existing LedgerLens project containing the real corpus and frozen release."
}
# Never rebuild the DB, alter the frozen release script, or rerun paid training/evaluation.
Invoke-Python -c "import fastapi,pydantic,httpx,numpy,sklearn,dotenv,uvicorn"
Invoke-Python .\ledgerlens_product.py --verify
Invoke-Python .\ledger_release.py --self-test
Invoke-Python .\test_ledgerlens_product.py
if ($IndependentReview) {
    if (!(Test-Path ".\ledger_final_audit.py")) { throw "Previous assurance package is required for independent review." }
    # Explicit switch means permission to send the published reference and cited evidence to the configured independent provider.
    Invoke-Python .\ledger_final_audit.py --independent --allow-external-reference --workers 4
}
if ($HumanScore) { Invoke-Python .\ledger_final_audit.py --human-score }
Write-Host "PASS: Offline product verification completed. Frozen results retained." -ForegroundColor Green
if (!$NoLaunch) {
    Write-Host "LedgerLens: http://127.0.0.1:$Port" -ForegroundColor Cyan
    Write-Host "Press Ctrl+C to stop. Local search costs no API credits."
    Invoke-Python -m uvicorn ledgerlens_product:create_app --factory --host 127.0.0.1 --port $Port
}
