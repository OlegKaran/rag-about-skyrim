param([string]$Python = "3.12")
$ErrorActionPreference = "Stop"
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $uv = Get-Command uv -ErrorAction Stop
    $interpreter = '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $interpreter)) {
        & $uv.Source venv --python $Python .venv
        if ($LASTEXITCODE) { throw "Failed to create .venv" }
    }
    & $uv.Source pip install --python $interpreter 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE) { throw "Failed to install CPU PyTorch" }
    & $uv.Source pip install --python $interpreter -r requirements\windows.lock.txt
    if ($LASTEXITCODE) { throw "Failed to install runtime dependencies" }
    & $uv.Source pip install --python $interpreter --no-deps -e .
    if ($LASTEXITCODE) { throw "Failed to install TES Assistant" }
    & $uv.Source pip check --python $interpreter
    if ($LASTEXITCODE) { throw "Dependency check failed" }
    Write-Host "Ready. Interpreter: $interpreter"
} finally {
    Pop-Location
}
