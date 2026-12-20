param([switch] $PlanOnly)

# Runs seed 43 and 44 sequentially; seed 42 results are read-only context.
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "Missing project Python: $python" }
$env:PYTHONPATH = Join-Path $repo 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '4'
$env:TORCH_HOME = Join-Path $env:USERPROFILE '.cache\torch'
$logDir = Join-Path $repo 'data\cache\verification\experiment8b_runs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir ("run_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
if (Test-Path -LiteralPath $log) { throw "Log already exists: $log" }
$lockStream = $null

function Write-Log([string] $Message) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Write-Host $line
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

try {
    Write-Log "Repository: $repo"
    Write-Log "Log: $log"
    if (-not $PlanOnly) {
        # The OS releases this exclusive handle after a crash or interruption.
        $lockPath = Join-Path $logDir 'experiment8b.lock'
        $lockStream = [System.IO.File]::Open($lockPath, [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    }
    $arguments = @('-u', 'scripts/experiment8b.py')
    if ($PlanOnly) { $arguments += '--plan-only' }
    $oldPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $python @arguments 2>&1 | ForEach-Object {
            $line = $_.ToString()
            Write-Host $line
            Add-Content -LiteralPath $log -Value $line -Encoding UTF8
        }
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $oldPreference }
    if ($code -ne 0) { throw "Experiment 8B stopped with exit code $code" }
    if ($PlanOnly) { Write-Log 'Plan complete; no training or evaluation started.' }
    else { Write-Log 'Experiment 8B completed. No commits or pushes were made.' }
} catch {
    Write-Log ("STOPPED: " + $_.Exception.Message)
    Write-Log 'Existing checkpoints and reports were preserved; inspect the log before rerunning.'
    exit 1
} finally {
    if ($null -ne $lockStream) { $lockStream.Dispose() }
}
