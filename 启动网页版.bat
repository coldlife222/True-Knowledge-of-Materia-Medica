@echo off
chcp 65001 >nul
title BenCaoShiZhen - Web UI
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
echo  BenCaoShiZhen  Web UI starting
echo    PC    : http://localhost:8501
echo    Phone : http://YOUR-LAN-IP:8501  ^(same Wi-Fi, run ipconfig^)
echo    Stop  : close this window
echo ============================================================
echo.
".venv\Scripts\python.exe" -m streamlit run src/app.py --server.address 0.0.0.0 --server.port 8501
pause