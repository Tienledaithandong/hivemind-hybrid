@echo off
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" web.py --open
if errorlevel 1 (
  echo.
  echo Xem huong dan cai dat Python va PyTorch trong README.md.
  pause
)
