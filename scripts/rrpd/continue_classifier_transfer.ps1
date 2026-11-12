param([int]$WaitProcessId = 22576)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$env:CUDA_VISIBLE_DEVICES = '1'
$python = 'D:\anaconda\envs\cv_env\python.exe'
if (Get-Process -Id $WaitProcessId -ErrorAction SilentlyContinue) {
    Wait-Process -Id $WaitProcessId -ErrorAction SilentlyContinue
}
$sar = 'outputs/sar_adp/mstar_soc/resnet18/evaluate/2026-11-12/benchmark__s20261103__092329_08164b19'
$meta = Get-Content -LiteralPath "$sar/metadata.json" -Raw -Encoding UTF8 | ConvertFrom-Json
if ($meta.status -ne 'completed') { throw 'SAR-ADP evaluation did not complete; do not start the next GPU stage.' }
& $python -X utf8 scripts/rrpd/evaluate.py --config configs/experiments/rrpd/classifier_transfer_pgd.yaml `
    --set device=cuda:0 --set limits.test=null --set evaluation.batch_size=16 `
    --set rrpd.experts.adversarial=outputs/rrpd/mstar_soc/resnet18/train_expert_adversarial/2026-11-10/benchmark__s20261103__043231_46246f5d/checkpoints/best.pt `
    --set rrpd.experts.purified=outputs/rrpd/mstar_soc/resnet18/train_expert_purified/2026-11-10/benchmark__s20261103__043542_f0ee1b5d/checkpoints/best.pt
if ($LASTEXITCODE -ne 0) { throw "RRPD transfer evaluation exited with $LASTEXITCODE" }
