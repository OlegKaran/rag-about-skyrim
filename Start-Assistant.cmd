@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-companion\Scripts\pythonw.exe" (
  echo First run: powershell -File scripts\setup_companion.ps1
  pause
  exit /b 1
)
start "" ".venv-companion\Scripts\pythonw.exe" "scripts\run_companion.py"
