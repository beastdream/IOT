$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
python -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Cannot create virtual environment' }
& .\.venv\Scripts\python.exe -c "from importlib.metadata import packages_distributions; raise SystemExit(int('onnxruntime' not in packages_distributions().get('onnxruntime', [])))"
if ($LASTEXITCODE -eq 0) {
    # Both wheels install the same Python module. Remove the CPU wheel first.
    & .\.venv\Scripts\python.exe -m pip uninstall -y onnxruntime
    if ($LASTEXITCODE -ne 0) { throw 'Cannot remove CPU ONNX Runtime. Stop the backend before running setup.' }
}
& .\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Backend dependency installation failed' }
if (-not (Test-Path -LiteralPath '.env')) {
    Copy-Item -LiteralPath '.env.example' -Destination '.env'
}
Push-Location frontend
try {
    npm.cmd ci
    if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed' }
    npm.cmd run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed' }
} finally { Pop-Location }
Write-Host 'Setup complete. Run scripts/run.ps1 and sign in with the Admin account (default: Admin / Admin@123456).'
