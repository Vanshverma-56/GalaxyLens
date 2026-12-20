param([switch] $PlanOnly)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "Missing project Python: $python" }
$env:PYTHONPATH = Join-Path $repo 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '4'
$env:TORCH_HOME = Join-Path $env:USERPROFILE '.cache\torch'
$logDir = Join-Path $repo 'data\cache\verification\experiment9b_runs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir ("run_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
if (Test-Path -LiteralPath $log) { throw "Log already exists: $log" }
$lock = $null
function Write-Log([string] $Message) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Write-Host $line
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}
try {
    Write-Log "Repository: $repo; log: $log"
    if (-not $PlanOnly) {
        $lock = [System.IO.File]::Open((Join-Path $logDir 'experiment9b.lock'), [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    }
    $arguments = @('-u', 'scripts/experiment9b.py')
    if ($PlanOnly) { $arguments += '--plan-only' }
    $old = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $python @arguments 2>&1 | ForEach-Object { $line = $_.ToString(); Write-Host $line; Add-Content -LiteralPath $log -Value $line -Encoding UTF8 }
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $old }
    if ($code -ne 0) { throw "Experiment 9B stopped with exit code $code" }
    if ($PlanOnly) { Write-Log 'PLAN COMPLETE: no training or inference started.' }
    else { Write-Log 'EXPERIMENT 9B COMPLETE: sequential runs and validation reports verified.' }
} catch {
    Write-Log ("STOPPED: " + $_.Exception.Message)
    Write-Log 'Existing checkpoints and reports preserved; inspect the log before restarting.'
    exit 1
} finally { if ($null -ne $lock) { $lock.Dispose() } }

