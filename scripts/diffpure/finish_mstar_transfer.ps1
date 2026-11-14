param(
    [Parameter(Mandatory=$true)][int]$EvaluationProcessId,
    [Parameter(Mandatory=$true)][string]$Run,
    [string]$Python = 'D:\anaconda\envs\cv_env\python.exe'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
if (Get-Process -Id $EvaluationProcessId -ErrorAction SilentlyContinue) {
    Wait-Process -Id $EvaluationProcessId -ErrorAction SilentlyContinue
}
$meta = Get-Content -LiteralPath "$Run/metadata.json" -Raw -Encoding UTF8 | ConvertFrom-Json
if ($meta.status -ne 'completed') { throw 'DiffPure evaluation incomplete; refusing complete-run audit.' }
& $Python -X utf8 scripts/common/audit_evaluation_records.py --run $Run
if ($LASTEXITCODE -ne 0) { throw 'Evaluation record audit failed' }
& $Python -X utf8 scripts/diffpure/audit_transfer_run.py --run $Run
if ($LASTEXITCODE -ne 0) { throw 'Saved transfer source audit failed' }
