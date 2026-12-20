$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$env:PYTHONPATH = Join-Path $repo 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '4'
$env:TORCH_HOME = Join-Path $env:USERPROFILE '.cache\torch'
$python = Join-Path $repo '.venv\Scripts\python.exe'
$logDir = Join-Path $repo 'data\cache\verification\experiment9b_runs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$lock = $null
try {
    $lock = [System.IO.File]::Open((Join-Path $logDir 'experiment9b.lock'), [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    & $python -u 'scripts/experiment9b_sustained.py'
    if ($LASTEXITCODE -ne 0) { throw "Sustained feasibility stopped with exit code $LASTEXITCODE" }
} finally { if ($null -ne $lock) { $lock.Dispose() } }
