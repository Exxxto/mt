param(
    [int]$DurationSeconds = 1800,
    [int]$MaxRecordingMiB = 2048,
    [int]$MinFreeMiB = 1024
)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "Bot environment not found: $python" }
& $python (Join-Path $PSScriptRoot 'bot.py') --collect-dataset --duration $DurationSeconds --diagnostics-dir (Join-Path $PSScriptRoot 'recordings') --diagnostics-max-mb $MaxRecordingMiB --min-free-mb $MinFreeMiB
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$env:MT_RECORDINGS_DIR = Join-Path $PSScriptRoot 'recordings'
$env:MT_ARTIFACTS_DIR = Join-Path $PSScriptRoot 'ml_artifacts'
& (Join-Path $PSScriptRoot '.venv-ml\Scripts\python.exe') -m utils.ml_pipeline run-all
exit $LASTEXITCODE
