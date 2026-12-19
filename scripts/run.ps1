param([int]$Port = 8001)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$interpreter = if (Test-Path -LiteralPath '.venv\Scripts\python.exe') { '.\.venv\Scripts\python.exe' } else { 'python' }
& $interpreter -m uvicorn backend.app.main:app --host 127.0.0.1 --port $Port
