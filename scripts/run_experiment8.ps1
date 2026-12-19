param([switch] $PlanOnly)

# Continue the validation-only Experiment 8 without Codex. Existing checkpoints
# and completed reports are preserved; ambiguous partial files cause a stop.
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "Missing project Python: $python" }
$env:PYTHONPATH = Join-Path $repo 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '4'
$env:TORCH_HOME = Join-Path $env:USERPROFILE '.cache\torch'
$logDir = Join-Path $repo 'data\cache\verification\experiment8_runs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir ("run_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
if (Test-Path -LiteralPath $log) { throw "Log already exists: $log" }

function Write-Log([string] $Message) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Write-Host $line
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

function Invoke-Python([string[]] $Arguments) {
    Write-Log ("Running Python: " + ($Arguments -join ' '))
    $oldPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $python -u @Arguments 2>&1 | ForEach-Object {
            $line = $_.ToString()
            Write-Host $line
            Add-Content -LiteralPath $log -Value $line -Encoding UTF8
        }
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $oldPreference }
    if ($code -ne 0) { throw "Python exited with code $code. See $log" }
}

try {
    Write-Log "Repository: $repo"
    Write-Log "Log: $log"
    foreach ($path in @('data\raw\Galaxy10_DECals.h5', 'data\cache\galaxy10_images.npy', 'data\cache\galaxy10_labels.npy', 'data\cache\cache_complete.json', 'data\splits\split_seed42.json')) {
        if (-not (Test-Path -LiteralPath $path)) { throw "Required asset missing: $path" }
    }
    $splitHash = (Get-FileHash -LiteralPath 'data\splits\split_seed42.json' -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($splitHash -ne '050566a52760d19d8656d5f78244a7d6b8293ac00ab2412e78089050a982e5e5') { throw 'Frozen split checksum differs; stopping.' }
    $weights = Join-Path $env:TORCH_HOME 'hub\checkpoints\resnet18-f37072fd.pth'
    if (-not (Test-Path -LiteralPath $weights)) { throw "Official pretrained initialization is not cached: $weights" }
    if ((Get-FileHash -LiteralPath $weights -Algorithm SHA256).Hash.ToLowerInvariant() -ne 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec') { throw 'Pretrained weights checksum mismatch.' }
    Invoke-Python -Arguments @('scripts/check_experiment8_environment.py')
    if (-not $PlanOnly) {
        Write-Log 'Running the full test suite before continuing.'
        Invoke-Python -Arguments @('-m', 'pytest', '-q')
    }

    $models = @(
        @{ Name='baseline'; Architecture='torchvision_resnet18' },
        @{ Name='global_control'; Architecture='global_control_resnet18' },
        @{ Name='spatial_region'; Architecture='spatial_region_resnet18' }
    )
    foreach ($model in $models) {
        $reportDir = "reports/experiments/experiment8/$($model.Name)"
        $checkpointDir = "artifacts/checkpoints/experiment8/$($model.Name)"
        $summaryFile = Join-Path $reportDir 'summary.json'
        $arguments = @('scripts/train_experiment8.py', '--architecture', $model.Architecture, '--run-dir', $reportDir, '--checkpoint-dir', $checkpointDir, '--batch-size', '32', '--epochs', '12', '--seed', '42', '--patience', '4')
        if (Test-Path -LiteralPath $summaryFile) {
            $summary = Get-Content -LiteralPath $summaryFile -Raw | ConvertFrom-Json
            $completed = [int]$summary.completed_epochs
            if ($completed -lt 1 -or $completed -ne @($summary.history).Count) { throw "Invalid history in $summaryFile" }
            $epochName = 'epoch_{0:D2}' -f $completed
            $lastCheckpoint = Join-Path $checkpointDir ($epochName + '.pt')
            $epochReport = Join-Path $reportDir ($epochName + '.json')
            if (-not (Test-Path -LiteralPath $lastCheckpoint) -or -not (Test-Path -LiteralPath $epochReport)) { throw "Missing last completed epoch files for $($model.Name)" }
            $record = Get-Content -LiteralPath $epochReport -Raw | ConvertFrom-Json
            $actualHash = (Get-FileHash -LiteralPath $lastCheckpoint -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actualHash -ne $record.sha256.ToLowerInvariant()) { throw "Checkpoint checksum mismatch: $lastCheckpoint" }
            foreach ($item in (Get-ChildItem -LiteralPath $checkpointDir -File -Filter 'epoch_*.pt')) {
                if ($item.BaseName -match '^epoch_(\d+)$' -and [int]$Matches[1] -gt $completed) { throw "Unexpected later checkpoint: $($item.FullName). Inspect it; no files were changed." }
            }
            foreach ($item in (Get-ChildItem -LiteralPath $reportDir -File -Filter 'epoch_*.json')) {
                if ($item.BaseName -match '^epoch_(\d+)$' -and [int]$Matches[1] -gt $completed) { throw "Unexpected later epoch report: $($item.FullName). Inspect it; no files were changed." }
            }
            $bestCheckpoint = [string]$summary.best_checkpoint
            if (-not (Test-Path -LiteralPath $bestCheckpoint)) { throw "Selected best checkpoint is missing: $bestCheckpoint" }
            $bestReport = Join-Path $reportDir (([System.IO.Path]::GetFileNameWithoutExtension($bestCheckpoint)) + '.json')
            if (-not (Test-Path -LiteralPath $bestReport)) { throw "Selected best checkpoint report is missing: $bestReport" }
            $bestRecord = Get-Content -LiteralPath $bestReport -Raw | ConvertFrom-Json
            if ((Get-FileHash -LiteralPath $bestCheckpoint -Algorithm SHA256).Hash.ToLowerInvariant() -ne $bestRecord.sha256.ToLowerInvariant()) { throw "Selected best checkpoint checksum mismatch: $bestCheckpoint" }
            $best = [double]::NegativeInfinity; $stale = 0
            foreach ($row in $summary.history) {
                if ([double]$row.macro_f1 -gt $best) { $best = [double]$row.macro_f1; $stale = 0 } else { $stale++ }
            }
            if ($completed -ge 12 -or $stale -ge 4) {
                Write-Log "$($model.Name): already complete at epoch $completed (stale=$stale)."
                continue
            }
            Write-Log "$($model.Name): resuming after epoch $completed from $lastCheckpoint."
            $arguments += @('--resume', $lastCheckpoint)
        } elseif ((Test-Path -LiteralPath $reportDir) -or (Test-Path -LiteralPath $checkpointDir)) {
            Write-Log "$($model.Name): checking whether an interrupted pre-checkpoint run can be restarted safely."
            $arguments += '--resume-empty'
        } else {
            Write-Log "$($model.Name): starting a new isolated run."
        }
        if ($PlanOnly) { Write-Log ("Plan only; would run: " + ($arguments -join ' ')) }
        else { Invoke-Python -Arguments $arguments }
    }

    if ($PlanOnly) {
        Write-Log 'Plan complete. No training or evaluation was started.'
        exit 0
    }
    Write-Log 'Running validation-only comparison, robustness, and region ablations.'
    Invoke-Python -Arguments @('scripts/analyze_experiment8.py')
    Invoke-Python -Arguments @('scripts/finalize_experiment8.py')
    Write-Log 'Running the final full test suite.'
    Invoke-Python -Arguments @('-m', 'pytest', '-q')
    $git = Join-Path $env:LOCALAPPDATA 'Programs\Git\cmd\git.exe'
    if (-not (Test-Path -LiteralPath $git)) {
        $gitCommand = Get-Command git.exe -ErrorAction SilentlyContinue
        if ($null -eq $gitCommand) { throw 'Git was not found; run git diff --check manually.' }
        $git = $gitCommand.Source
    }
    & $git --no-pager diff --check
    if ($LASTEXITCODE -ne 0) { throw 'git diff --check failed.' }
    Write-Log 'Completed. No commit or push was performed.'
    Write-Log 'Report: reports/experiments/experiment8/README.md'
} catch {
    Write-Log ("STOPPED: " + $_.Exception.Message)
    Write-Log 'Existing checkpoints and reports were preserved. Resolve the issue and rerun this script.'
    exit 1
}
