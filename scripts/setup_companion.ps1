param([string]$Python = '3.12')
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $uv = Get-Command uv -ErrorAction Stop
    if (-not (Test-Path -LiteralPath '.venv-companion\Scripts\python.exe')) {
        & $uv.Source venv --python $Python .venv-companion
        if ($LASTEXITCODE) { throw 'Failed to create the companion environment' }
    }
    & $uv.Source pip sync --python .venv-companion\Scripts\python.exe requirements\companion.lock.txt
    if ($LASTEXITCODE) { throw 'Failed to install companion dependencies' }
    & $uv.Source pip check --python .venv-companion\Scripts\python.exe
    if ($LASTEXITCODE) { throw 'Dependency check failed' }
    Write-Host 'Ready. Open Start-Assistant.cmd. Model weights are not required on this PC.'
} finally {
    Pop-Location
}
