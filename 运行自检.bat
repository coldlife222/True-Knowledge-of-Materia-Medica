@echo off
chcp 65001 >nul
title BenCaoShiZhen - Self Check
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

echo [1/3] Import and model file check ...
".venv\Scripts\python.exe" -c "import numpy, onnxruntime, fastapi, streamlit, cv2, PIL, sys; print('OK numpy', numpy.__version__, '| onnxruntime', onnxruntime.__version__); sys.exit(0)"
echo.
echo [2/3] Smoke test on 13 classes ...
".venv\Scripts\python.exe" tools\smoke_test.py
echo.
echo [3/3] ONNX gate on 520 test images ...
".venv\Scripts\python.exe" tools\verify_onnx.py
echo.
echo Self-check finished. Two PASS = environment OK.
pause