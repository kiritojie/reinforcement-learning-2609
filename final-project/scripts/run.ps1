$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$projectDirectory = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$uvCommand = Get-Command uv.exe -ErrorAction SilentlyContinue
if ($uvCommand) {
    $uvExecutable = $uvCommand.Source
} else {
    $uvCandidates = @((Join-Path $env:LOCALAPPDATA 'Programs/uv/uv.exe'), (Join-Path $env:USERPROFILE '.local/bin/uv.exe'))
    $uvExecutable = $uvCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
if (-not $uvExecutable) { throw 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' }
$env:UV_CACHE_DIR = Join-Path $projectDirectory '.uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $projectDirectory '.tools/python'
$env:UV_PROJECT_ENVIRONMENT = Join-Path $projectDirectory '.venv'
$env:UV_LINK_MODE = 'copy'
$env:Path = (Split-Path $uvExecutable) + [IO.Path]::PathSeparator + $env:Path
Set-Location -LiteralPath $projectDirectory
$commandArguments = @($args)
if ($commandArguments.Count -eq 0) {
    Write-Host 'First run: .\Start.cmd setup'
    Write-Host 'Then: .\Start.cmd check'
    Write-Host 'Examples: .\Start.cmd random | .\Start.cmd train --config configs/smoke.json'
    return
}
if ($commandArguments[0] -eq 'setup') {
    & $uvExecutable python install 3.10.22 --no-bin
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $uvExecutable sync --project $projectDirectory --locked
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $uvExecutable run --project $projectDirectory --locked python main.py @commandArguments
exit $LASTEXITCODE
