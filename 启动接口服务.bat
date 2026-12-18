@echo off
chcp 65001 >nul
title BenCaoShiZhen - REST API
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo ============================================================
  echo  First run detected: no .venv yet.
  echo  Installing dependencies now ^(about 100 MB, needs internet^).
  echo  This happens only once.
  echo ============================================================
  echo.
  call "%~dp0install.bat"
)

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found. Run install.bat first.
  pause
  exit /b 1
)
if not exist "models\model.onnx" (
  echo [ERROR] models\model.onnx not found. Keep the whole folder together.
  pause
  exit /b 1
)

echo ============================================================
echo  BenCaoShiZhen  REST API starting
echo    Health : http://127.0.0.1:8000/health
echo    Upload : http://127.0.0.1:8000/docs
echo    Stop   : close this window
echo ============================================================
echo.
".venv\Scripts\python.exe" -m uvicorn src.api:app --host 127.0.0.1 --port 8000
pause