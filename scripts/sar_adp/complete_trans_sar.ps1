param(
    [Parameter(Mandatory=$true)][string]$DiffusionRun,
    [Parameter(Mandatory=$true)][string]$ClassifierRun,
    [int]$DiffusionProcessId = 0,
    [string]$Python = 'D:\anaconda\envs\cv_env\python.exe',
    [string]$Device = 'cuda:1'
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $root
$priorPath = (Resolve-Path -LiteralPath $DiffusionRun).Path
$classifierPath = (Resolve-Path -LiteralPath $ClassifierRun).Path
$pipeline = Join-Path $root ('outputs/sar_adp/pipelines/' + (Get-Date -Format 'yyyyMMdd_HHmmss_ffff'))
New-Item -ItemType Directory -Path $pipeline | Out-Null
$state = [ordered]@{diffusion_run=$priorPath; classifier_run=$classifierPath; status='waiting_for_diffusion'; stages=@()}
function Save-State {
    $state | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $pipeline 'pipeline.json') -Encoding UTF8
}
function Evaluate-Stage([string]$Name, [string[]]$Arguments) {
    $state.status = $Name
    Save-State
    $log = Join-Path $pipeline ($Name + '.log')
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $Python @Arguments 2>&1 | ForEach-Object {
            $line = $_.ToString()
            [System.IO.File]::AppendAllText($log, $line + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
            Write-Host $line
        }
    } finally {
        $ErrorActionPreference = $previousPreference
    }
    if ($LASTEXITCODE -ne 0) { throw "$Name exited with $LASTEXITCODE; see $log" }
    $runLines = @(Get-Content -LiteralPath $log -Encoding UTF8 | Where-Object { $_ -like 'RUN_DIR=*' })
    if ($runLines.Count -ne 1) { throw 'Expected one evaluation RUN_DIR' }
    $runPath = $runLines[0].Substring(8)
    $meta = Get-Content -LiteralPath (Join-Path $runPath 'metadata.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $summary = Get-Content -LiteralPath (Join-Path $runPath 'metrics/summary.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($meta.status -ne 'completed' -or $summary.count -ne 2425) { throw 'Incomplete full MSTAR evaluation' }
    $state.stages += @{name=$Name; run=$runPath; status=$meta.status}
    Save-State
}
Save-State
Write-Output ('PIPELINE_DIR=' + $pipeline)
try {
    if ($DiffusionProcessId -gt 0) {
        $job = Get-Process -Id $DiffusionProcessId -ErrorAction SilentlyContinue
        if ($null -ne $job) { $job.WaitForExit() }
    }
    $prior = Get-Content -LiteralPath (Join-Path $priorPath 'metadata.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $classifier = Get-Content -LiteralPath (Join-Path $classifierPath 'metadata.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($prior.status -ne 'completed' -or $prior.method -ne 'sar_adp' -or $prior.task -ne 'train_diffusion' -or $prior.artifacts.training_result.steps -ne 1000000) {
        throw 'Require completed full million-step SAR-ADP diffusion training'
    }
    if ($classifier.status -ne 'completed' -or $classifier.task -ne 'train_augmented_classifier' -or $classifier.artifacts.training_result.role -ne 'augmented') {
        throw 'Require completed augmented classifier training'
    }
    $priorWeight = Join-Path $priorPath 'checkpoints/best.pt'
    $classifierWeight = Join-Path $classifierPath 'checkpoints/best.pt'
    $state['prior_sha256'] = (Get-FileHash -LiteralPath $priorWeight -Algorithm SHA256).Hash.ToLowerInvariant()
    $state['classifier_sha256'] = (Get-FileHash -LiteralPath $classifierWeight -Algorithm SHA256).Hash.ToLowerInvariant()
    Save-State
    $evalArgs = @('-X','utf8','scripts/sar_adp/evaluate.py','--config','configs/experiments/sar_adp/trans_sar.yaml',
        '--set',"diffusion.checkpoint=$priorWeight",'--set',"classifier.checkpoint=$classifierWeight",'--set',"device=$Device",'--set','limits.test=null')
    Evaluate-Stage 'clean' ($evalArgs + @('--set','attacks=[]'))
    Evaluate-Stage 'attacks' $evalArgs
    $state.status = 'completed'
    Save-State
} catch {
    $state.status = 'failed'
    $state['error'] = $_.Exception.Message
    Save-State
    throw
}
