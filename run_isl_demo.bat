@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Project Python environment is missing. See README.md.
  pause
  exit /b 1
)
if not exist "checkpoints\include_mvp_v1.pt" (
  echo Model checkpoint is missing. See README.md.
  pause
  exit /b 1
)
powershell -NoProfile -Command "try { if ((Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:7866/config' -TimeoutSec 2).StatusCode -eq 200) { exit 0 } } catch {}; exit 1"
if %errorlevel% equ 0 (
  start "" "http://127.0.0.1:7866"
  exit /b 0
)
set GRADIO_ANALYTICS_ENABLED=False
".venv\Scripts\python.exe" -B app_mvp.py --port 7866
pause
