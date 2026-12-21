param([switch] $PlanOnly)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$env:PYTHONPATH = "$repo;$(Join-Path $repo 'src')"
$env:PYTHONDONTWRITEBYTECODE = '1'
$python = Join-Path $repo '.venv\Scripts\python.exe'
$argsList = @('-u','scripts/gz2_pilot_evaluate.py')
if ($PlanOnly) { $argsList += '--plan-only' }
& $python @argsList
if ($LASTEXITCODE -ne 0) { throw "GZ2 pilot failed with exit code $LASTEXITCODE" }
