param([ValidateSet('lexical','hybrid')][string]$Retrieval='lexical')
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$python = '.\.venv-ledger\Scripts\python.exe'
if (!(Test-Path $python)) {
    py -3.13 -m venv .venv-ledger
    if ($LASTEXITCODE) { throw 'Python 3.12 is required.' }
}
& $python -m pip install -r requirements-web.txt
if ($LASTEXITCODE) { throw 'Dependency installation failed.' }
if (!(Test-Path 'data/evidence.sqlite')) {
    & $python -m src.datasets
    if ($LASTEXITCODE) { throw 'Corpus preparation failed.' }
}
& $python check.py
if ($LASTEXITCODE) { throw 'Corpus checks failed.' }
$env:FIN_RETRIEVAL=$Retrieval
& $python -m uvicorn api:create_app --factory --host 127.0.0.1 --port 8000
