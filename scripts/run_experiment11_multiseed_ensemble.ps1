param([switch] $PlanOnly)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$env:PYTHONPATH = Join-Path $repo 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$python = Join-Path $repo '.venv\Scripts\python.exe'
$logs = Join-Path $repo 'data\cache\verification\experiment11_multiseed_ensemble_runs'
New-Item -ItemType Directory -Path $logs -Force | Out-Null
$log = Join-Path $logs ("run_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
$stream = [System.IO.File]::Open($log, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::Read)
$writer = New-Object System.IO.StreamWriter($stream, (New-Object System.Text.UTF8Encoding($false)))
$writer.AutoFlush = $true
try {
    $argsList = @('-u','scripts/experiment11_multiseed_ensemble.py')
    if ($PlanOnly) { $argsList += '--plan-only' }
    $old=$ErrorActionPreference
    try {
        $ErrorActionPreference='Continue'
        & $python @argsList 2>&1 | ForEach-Object { $line=$_.ToString(); Write-Host $line; try { $writer.WriteLine($line) } catch { throw 'Log write failed' } }
        $code=$LASTEXITCODE
    } finally { $ErrorActionPreference=$old }
    if ($code -ne 0) { throw "Evaluation failed with exit code $code" }
    Write-Host "Log: $log"
} finally { $writer.Dispose() }
