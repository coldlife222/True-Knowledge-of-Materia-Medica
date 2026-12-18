@echo off
chcp 65001 >nul
title BenCaoShiZhen - Self Check
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found. Run install.bat first.
  pause
  exit /b 1
)
echo [1/2] Smoke test on 13 classes ...
".venv\Scripts\python.exe" tools\smoke_test.py
echo.
echo [2/2] ONNX gate on 520 test images ...
".venv\Scripts\python.exe" tools\verify_onnx.py
echo.
echo Self-check finished. Two PASS = environment OK.
pause