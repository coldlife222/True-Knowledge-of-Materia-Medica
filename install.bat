@echo off
chcp 65001 >nul
title BenCaoShiZhen - Install
setlocal enabledelayedexpansion
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
cd /d "%~dp0"

echo ============================================================
echo  BenCaoShiZhen  dependency installer
echo  Repo : %CD%
echo ============================================================
echo.

set "PYCMD="
where python >nul 2>nul && set "PYCMD=python"
if not defined PYCMD where py >nul 2>nul && set "PYCMD=py"
if not defined PYCMD (
  echo [ERROR] Python not found.
  echo Install Python 3.10-3.13 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH", then run this file again.
  pause
  exit /b 1
)

echo Using: !PYCMD!
!PYCMD! -c "import sys; print('Python', sys.version.split()[0]); assert sys.version_info >= (3,10), 'Need Python 3.10+'; assert sys.version_info < (3,14), 'Use Python 3.13 or lower'"
if errorlevel 1 (
  echo [ERROR] Python version not supported. Please install Python 3.10-3.13.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment .venv ...
  !PYCMD! -m venv .venv
  if errorlevel 1 ( echo [ERROR] venv creation failed. & pause & exit /b 1 )
) else (
  echo Virtual environment .venv already exists, reusing it.
)

set "VPY=%CD%\.venv\Scripts\python.exe"
echo Upgrading pip ...
"%VPY%" -m pip install --upgrade pip --disable-pip-version-check -q
echo Installing requirements-serve.txt (about 100 MB, needs internet) ...
"%VPY%" -m pip install -r requirements-serve.txt --disable-pip-version-check
if errorlevel 1 (
  echo.
  echo [ERROR] pip install failed. If your network is slow, retry with a mirror:
  echo   "%VPY%" -m pip install -r requirements-serve.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  pause
  exit /b 1
)

echo.
echo Verifying environment ...
"%VPY%" -c "import numpy, onnxruntime, fastapi, streamlit, cv2, PIL; print('OK numpy', numpy.__version__, '| onnxruntime', onnxruntime.__version__, '| streamlit', streamlit.__version__)"
if errorlevel 1 ( echo [ERROR] verification failed. & pause & exit /b 1 )

echo.
echo ============================================================
echo  Done. Next steps:
echo    run_web.bat   - start Web UI  http://localhost:8501
echo    run_api.bat   - start REST API http://127.0.0.1:8000/docs
echo    check.bat     - self test (13 classes + 520-image gate)
echo ============================================================
pause