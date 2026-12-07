$ErrorActionPreference = 'Stop'

$runs = @(
    @{ Seed = 1; Source = 'dqn_v11_replay50k_early500k_v3af10_ar8_1500k_seed1' }
    @{ Seed = 2; Source = 'dqn_v11_replay50k_early500k_v3af10_ar8_1500k_seed2' }
    @{ Seed = 4; Source = 'dqn_v8_early500k_v3af10_ar8_1m_seed4' }
    @{ Seed = 5; Source = 'dqn_v12_new_seed5_1500k' }
    @{ Seed = 6; Source = 'dqn_v12_new_seed6_1500k' }
    @{ Seed = 7; Source = 'dqn_v12_new_seed7_1500k' }
)

Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($run in $runs) {
        $sourceCheckpoint = "output/dqn/$($run.Source)/best_model.pt"
        if (-not (Test-Path -LiteralPath $sourceCheckpoint -PathType Leaf)) {
            throw "Missing checkpoint: $sourceCheckpoint"
        }
    }

    uv sync --locked
    if ($LASTEXITCODE -ne 0) { throw 'uv sync --locked failed.' }
    $python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    & $python -c 'from project_setup import prepare_game; prepare_game()'
    if ($LASTEXITCODE -ne 0) { throw 'Game setup failed.' }

    $batch = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    $logDir = Join-Path $PSScriptRoot "output/v13_warm_start_logs_$batch"
    New-Item -ItemType Directory -Path $logDir | Out-Null

    foreach ($run in $runs) {
        $runName = "dqn_v13_warm500k_seed$($run.Seed)_$batch"
        $trainingArgs = @(
            '-u', 'train_dqn.py', 'train',
            '--init-checkpoint', "output/dqn/$($run.Source)/best_model.pt",
            '--initial-epsilon', '0.05', '--seed', "$($run.Seed)",
            '--state-dim', '68', '--reward', 'v3a_f10', '--action-repeat', '8',
            '--n-step', '1', '--gamma', '0.99', '--learning-rate', '0.0001',
            '--replay-capacity', '100000', '--total-steps', '500000', '--warmup-steps', '50000',
            '--eval-initial', '--eval-every', '10000', '--checkpoint-every', '100000', '--run-name', $runName
        )
        $process = Start-Process -FilePath $python -ArgumentList $trainingArgs `
            -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput (Join-Path $logDir "$runName.out.log") `
            -RedirectStandardError (Join-Path $logDir "$runName.err.log")
        [PSCustomObject]@{ Seed = $run.Seed; PID = $process.Id; Run = $runName; LogDirectory = $logDir }
    }
}
finally {
    Pop-Location
}
