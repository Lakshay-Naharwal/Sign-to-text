@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Project Python environment is missing. See README_MVP.md.
  pause
  exit /b 1
)
set GRADIO_ANALYTICS_ENABLED=False
".venv\Scripts\python.exe" -B collect_isldata.py --port 7863
pause
