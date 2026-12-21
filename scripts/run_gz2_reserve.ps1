param([switch] $PlanOnly, [switch] $Download)
$ErrorActionPreference='Stop'
if ($PlanOnly -and $Download) { throw 'Choose one mode.' }
$repo=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$env:PYTHONPATH="$repo;$(Join-Path $repo 'src')"
$env:PYTHONDONTWRITEBYTECODE='1'
$python=Join-Path $repo '.venv\Scripts\python.exe'
$argsList=@('-u','scripts/gz2_reserve_evaluate.py')
if ($PlanOnly) {$argsList+='--plan-only'}
if ($Download) {$argsList+='--download'}
& $python @argsList
if ($LASTEXITCODE -ne 0) { throw "Reserve operation failed with exit code $LASTEXITCODE; review outputs before retrying." }
