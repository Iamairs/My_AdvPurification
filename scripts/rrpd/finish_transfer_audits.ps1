param(
    [Parameter(Mandatory=$true)][int]$EvaluationProcessId,
    [Parameter(Mandatory=$true)][string]$Run
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$env:CUDA_VISIBLE_DEVICES = '1'
$python = 'D:\anaconda\envs\cv_env\python.exe'
if (Get-Process -Id $EvaluationProcessId -ErrorAction SilentlyContinue) {
    Wait-Process -Id $EvaluationProcessId -ErrorAction SilentlyContinue
}
$meta = Get-Content -LiteralPath "$Run/metadata.json" -Raw -Encoding UTF8 | ConvertFrom-Json
if ($meta.status -ne 'completed') { throw 'Transfer evaluation incomplete; no complete audit claim.' }
& $python -X utf8 scripts/common/audit_evaluation_records.py --run $Run
if ($LASTEXITCODE -ne 0) { throw 'Record audit failed' }
# The evaluation has exited. Replay uses the same physical GPU, sequentially.
& $python -X utf8 scripts/rrpd/audit_classifier_transfer.py --run $Run --device cuda:0
if ($LASTEXITCODE -ne 0) { throw 'Classifier transfer audit failed' }
