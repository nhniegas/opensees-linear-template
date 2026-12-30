@echo off
setlocal
set "OSD_JOB="
set "PYTHONPATH=%~dp0core"
set "PYTHONIOENCODING=utf-8"
if not exist "%~dp0.venv\Scripts\python.exe" (echo Run setup.ps1 first. & exit /b 2)
"%~dp0.venv\Scripts\python.exe" -m osd.cli %*
