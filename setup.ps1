# Makes .venv with the locked packages (Python 3.12) and checks that everything works.
# Run once in the master and once in every job:  powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) {
    Write-Host 'uv is not installed. Install it (https://docs.astral.sh/uv/) with:  winget install astral-sh.uv'
    exit 2
}
$groups = @('--no-dev')
if (Test-Path (Join-Path $PSScriptRoot 'tests')) { $groups = @() }
& $uv sync --frozen @groups
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& (Join-Path $PSScriptRoot 'osd.cmd') doctor
exit $LASTEXITCODE
