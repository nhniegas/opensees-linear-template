# Makes .venv with the locked packages (Python 3.12) and checks that everything works.
# Run once in the template folder (jobs use its packages), or in an unpacked archive:  powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) {
    Write-Host 'uv is not installed. Install it (https://docs.astral.sh/uv/) with:  winget install astral-sh.uv'
    exit 2
}
$groups = @('--no-dev')
if (Test-Path (Join-Path $PSScriptRoot 'tests')) { $groups = @() }
# --inexact: packages put in by hand stay (the OpenSeesPy course uses opsvis from here)
& $uv sync --frozen --inexact @groups
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
# which packages these are: a job checks it against the version it is fixed to
Copy-Item (Join-Path $PSScriptRoot 'uv.lock') (Join-Path $PSScriptRoot '.venv\uv.lock') -Force
& (Join-Path $PSScriptRoot '.venv\Scripts\python.exe') -c "import sys; sys.path.insert(0, 'core'); from osd import jobs; jobs.install(sys.argv[1])" $uv
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& (Join-Path $PSScriptRoot 'osd.cmd') doctor
exit $LASTEXITCODE
