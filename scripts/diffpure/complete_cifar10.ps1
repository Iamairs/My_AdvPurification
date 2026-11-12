param(
    [Parameter(Mandatory=$true)][string]$CleanRun,
    [int]$CleanProcessId = 0,
    [string]$Python = 'D:\anaconda\envs\cv_env\python.exe',
    [string]$Device = 'cuda:0'
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $root
$cleanPath = (Resolve-Path -LiteralPath $CleanRun).Path
$pipeline = Join-Path $root ('outputs/diffpure/pipelines/' + (Get-Date -Format 'yyyyMMdd_HHmmss_ffff'))
New-Item -ItemType Directory -Path $pipeline | Out-Null
$state = [ordered]@{clean_run=$cleanPath; status='waiting_for_clean'; attack_run=$null}
function Save-State {
    $state | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $pipeline 'pipeline.json') -Encoding UTF8
}
Save-State
Write-Output ('PIPELINE_DIR=' + $pipeline)
try {
    if ($CleanProcessId -gt 0) {
        $job = Get-Process -Id $CleanProcessId -ErrorAction SilentlyContinue
        if ($null -ne $job) { $job.WaitForExit() }
    }
    $metadata = Get-Content -LiteralPath (Join-Path $cleanPath 'metadata.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $summary = Get-Content -LiteralPath (Join-Path $cleanPath 'metrics/summary.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($metadata.status -ne 'completed' -or $metadata.method -ne 'diffpure' -or $summary.count -ne 10000) {
        throw 'Require completed full CIFAR clean evaluation before starting attacks'
    }
    # Bind attacks to exactly the two checkpoint files used by the clean run.
    $models = $metadata.artifacts.models
    foreach ($record in @($models.classifier, $models.diffusion)) {
        if ((Get-FileHash -LiteralPath $record.path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $record.sha256) {
            throw 'Model checkpoint changed since clean evaluation'
        }
    }
    $attackArgs = @('-X','utf8','run.py','evaluate','--config','configs/experiments/diffpure/cifar10_sde.yaml',
        '--set',"classifier.checkpoint=$($models.classifier.path)",
        '--set',"diffusion.checkpoint=$($models.diffusion.path)",
        '--set',"device=$Device",'--set','limits.test=null',
        '--set','reproduction.variant=cifar10_mirror_score_sde_final_resnet18_full_adaptive_attacks')
    $state.status = 'running_attacks'
    Save-State
    $log = Join-Path $pipeline 'attacks.log'
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $Python @attackArgs 2>&1 | ForEach-Object {
            $line = $_.ToString()
            [System.IO.File]::AppendAllText($log, $line + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
            Write-Host $line
        }
    } finally {
        $ErrorActionPreference = $previousPreference
    }
    if ($LASTEXITCODE -ne 0) { throw "Adaptive evaluation exited with $LASTEXITCODE; see $log" }
    $runLines = @(Get-Content -LiteralPath $log -Encoding UTF8 | Where-Object { $_ -like 'RUN_DIR=*' })
    if ($runLines.Count -ne 1) { throw 'Missing unique adaptive run path' }
    $state.attack_run = $runLines[0].Substring(8)
    $result = Get-Content -LiteralPath (Join-Path $state.attack_run 'metadata.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($result.status -ne 'completed') { throw 'Adaptive evaluation incomplete' }
    $state.status = 'completed'
    Save-State
} catch {
    $state.status = 'failed'
    $state['error'] = $_.Exception.Message
    Save-State
    throw
}
