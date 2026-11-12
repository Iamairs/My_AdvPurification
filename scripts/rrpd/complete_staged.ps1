param(
    [Parameter(Mandatory=$true)][string]$DataRun,
    [int]$DataProcessId = 0,
    [string]$Python = 'D:\anaconda\envs\cv_env\python.exe',
    [string]$Device = 'cuda:0'
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $root
$dataPath = (Resolve-Path -LiteralPath $DataRun).Path
$pipeline = Join-Path $root ('outputs/rrpd/pipelines/' + (Get-Date -Format 'yyyyMMdd_HHmmss_ffff'))
New-Item -ItemType Directory -Path $pipeline | Out-Null
$state = [ordered]@{data_run=$dataPath; config='configs/experiments/rrpd/local_staged.yaml'; status='waiting_for_data'; stages=@()}
function Save-State {
    $state | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $pipeline 'pipeline.json') -Encoding UTF8
}
function Run-Stage([string]$Name, [string[]]$Arguments) {
    $log = Join-Path $pipeline ($Name + '.log')
    Write-Host ('STAGE=' + $Name)
    $state.status = $Name
    Save-State
    $previousPreference = $ErrorActionPreference
    try {
        # Windows PowerShell treats native stderr (including warnings) as ErrorRecord.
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
    if ($runLines.Count -ne 1) { throw "Expected one RUN_DIR in $log" }
    $runPath = $runLines[0].Substring(8)
    $meta = Get-Content -LiteralPath (Join-Path $runPath 'metadata.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($meta.status -ne 'completed') { throw "Stage $Name did not complete" }
    $state.stages += @{name=$Name; run=$runPath; status=$meta.status}
    Save-State
    return $runPath
}
Save-State
Write-Output ('PIPELINE_DIR=' + $pipeline)
try {
    if ($DataProcessId -gt 0) {
        # Wait only for the already running data job. Completion is verified below.
        $job = Get-Process -Id $DataProcessId -ErrorAction SilentlyContinue
        if ($null -ne $job) { $job.WaitForExit() }
    }
    $data = Get-Content -LiteralPath (Join-Path $dataPath 'metadata.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($data.status -ne 'completed' -or $data.task -ne 'build_expert_data' -or $data.method -ne 'rrpd') {
        throw 'RRPD data job must complete successfully before training experts'
    }
    $paths = $data.artifacts.expert_data
    foreach ($role in @('adversarial','purified')) {
        $manifest = Get-Content -LiteralPath (Join-Path $paths.$role 'manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($manifest.profile -eq 'smoke' -or $manifest.role -ne $role) { throw 'Wrong expert data profile or role' }
        $train = @($manifest.records | Where-Object {$_.split -eq 'train'}).Count
        $val = @($manifest.records | Where-Object {$_.split -eq 'val'}).Count
        if ($train -ne 2334 -or $val -ne 413) { throw "Expected complete MSTAR train/val for $role" }
    }
    $config = 'configs/experiments/rrpd/local_staged.yaml'
    $weights = @{}
    foreach ($role in @('adversarial','purified')) {
        $argsForRole = @('-X','utf8','scripts/rrpd/train_expert.py','--config',$config,'--role',$role,
            '--set',"rrpd.expert_data.adversarial=$($paths.adversarial)",
            '--set',"rrpd.expert_data.purified=$($paths.purified)",'--set',"device=$Device")
        $runPath = Run-Stage $role $argsForRole
        $weights[$role] = Join-Path $runPath 'checkpoints/best.pt'
        if (-not (Test-Path -LiteralPath $weights[$role])) { throw 'Missing trained expert checkpoint' }
    }
    $evalArgs = @('-X','utf8','scripts/rrpd/evaluate.py','--config',$config,
        '--set',"rrpd.experts.adversarial=$($weights.adversarial)",
        '--set',"rrpd.experts.purified=$($weights.purified)",'--set',"device=$Device")
    # Complete clean evaluation first; then retain the full configured PGD/AA attacks.
    $null = Run-Stage 'clean' ($evalArgs + @('--set','attacks=[]'))
    $null = Run-Stage 'attacks' $evalArgs
    $state.status = 'completed'
    Save-State
} catch {
    $state.status = 'failed'
    $state['error'] = $_.Exception.Message
    Save-State
    throw
}
