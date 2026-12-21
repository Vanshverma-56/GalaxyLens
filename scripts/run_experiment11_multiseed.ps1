param([switch] $PlanOnly)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$env:PYTHONPATH = Join-Path $repo 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '4'
$python = Join-Path $repo '.venv\Scripts\python.exe'
$dir = Join-Path $repo 'data\cache\verification\experiment11_multiseed_runs'
New-Item -ItemType Directory -Path $dir -Force | Out-Null
$log = Join-Path $dir ("run_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
$stream = [System.IO.File]::Open($log, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::Read)
$writer = New-Object System.IO.StreamWriter($stream, (New-Object System.Text.UTF8Encoding($false)))
$writer.AutoFlush = $true
$lock = $null
try {
    if (-not $PlanOnly) { $lock = [System.IO.File]::Open((Join-Path $dir 'experiment11_multiseed.lock'), [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None) }
    $argsList = @('-u','scripts/experiment11_multiseed.py')
    if ($PlanOnly) { $argsList += '--plan-only' }
    $old=$ErrorActionPreference
    try {
        $ErrorActionPreference='Continue'
        & $python @argsList 2>&1 | ForEach-Object { $line=$_.ToString(); Write-Host $line; try { $writer.WriteLine($line) } catch { throw 'Log write failed' } }
        $code=$LASTEXITCODE
    } finally { $ErrorActionPreference=$old }
    if ($code -ne 0) { throw "Experiment stopped with exit code $code" }
    Write-Host "Log: $log"
} finally {
    if ($null -ne $lock) { $lock.Dispose() }
    $writer.Dispose()
}
