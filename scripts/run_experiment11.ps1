param([switch] $PlanOnly, [switch] $Feasibility)
$ErrorActionPreference = 'Stop'
if ($PlanOnly -and $Feasibility) { throw 'Choose PlanOnly or Feasibility, not both.' }
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "Missing project Python: $python" }
$env:PYTHONPATH = Join-Path $repo 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '4'
$logDir = Join-Path $repo 'data\cache\verification\experiment11_runs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir ("run_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
$lock = $null
$logStream = [System.IO.File]::Open($log, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::Read)
$logWriter = New-Object System.IO.StreamWriter($logStream, (New-Object System.Text.UTF8Encoding($false)))
$logWriter.AutoFlush = $true
function Write-Log([string] $Message) {
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Write-Host $line
    $logWriter.WriteLine($line)
}
try {
    Write-Log "Repository: $repo; log: $log"
    if (-not $PlanOnly) {
        $lock = [System.IO.File]::Open((Join-Path $logDir 'experiment11.lock'), [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    }
    $arguments = @('-u', 'scripts/experiment11.py')
    if ($PlanOnly) { $arguments += '--plan-only' }
    if ($Feasibility) { $arguments += '--feasibility' }
    $old = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $python @arguments 2>&1 | ForEach-Object {
            $line = $_.ToString(); Write-Host $line
            try { $logWriter.WriteLine($line) } catch { throw "Execution log write failed: $($_.Exception.Message)" }
        }
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $old }
    if ($code -ne 0) { throw "Experiment 11 stopped with exit code $code" }
    Write-Log 'COMPLETE: inspect the plan, feasibility output, or pilot report above.'
} catch {
    $message = "STOPPED: " + $_.Exception.Message
    Write-Host $message
    try { $logWriter.WriteLine($message) } catch { Write-Host 'The execution log could not be written.' }
    Write-Host 'Existing experiment data and checkpoints were preserved; inspect the log.'
    exit 1
} finally {
    if ($null -ne $lock) { $lock.Dispose() }
    $logWriter.Dispose()
}
