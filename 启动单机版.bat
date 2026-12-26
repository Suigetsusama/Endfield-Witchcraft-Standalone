@echo off
setlocal
cd /d "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto CHECK_DEPS

where python >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python 3.10+ not found. Please install Python and check "Add Python to PATH".
  pause
  exit /b 1
)

echo [First Run] Creating virtual environment .venv ...
python -m venv .venv
if errorlevel 1 (
  echo [ERROR] Failed to create .venv.
  pause
  exit /b 1
)

:CHECK_DEPS
"%VENV_PY%" -c "import PyQt6, numpy" >nul 2>&1
if not errorlevel 1 goto RUN_APP

echo [First Run] Installing dependencies (PyQt6, numpy) ...
"%VENV_PY%" -m pip install --disable-pip-version-check -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
if errorlevel 1 (
  echo [Retry] Mirror failed, retrying default PyPI ...
  "%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt
)
if errorlevel 1 (
  echo [ERROR] Dependency installation failed. Please check your network.
  pause
  exit /b 1
)

:RUN_APP
"%VENV_PY%" main.py %*
if errorlevel 1 pause
