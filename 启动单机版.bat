@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto CHECK_DEPS

where python >nul 2>&1
if errorlevel 1 (
  echo [错误] 未检测到 Python，请先安装 Python 3.10+ 并勾选 "Add Python to PATH"。
  pause
  exit /b 1
)

echo [首次启动] 正在创建独立虚拟环境 .venv ...
python -m venv .venv
if errorlevel 1 (
  echo [错误] 创建虚拟环境失败，请检查 Python 安装是否完整。
  pause
  exit /b 1
)

:CHECK_DEPS
"%VENV_PY%" -c "import PyQt6, numpy" >nul 2>&1
if not errorlevel 1 goto RUN_APP

echo [首次启动] 正在安装依赖（PyQt6 / numpy）...
"%VENV_PY%" -m pip install --disable-pip-version-check -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
if errorlevel 1 (
  echo [重试] 清华镜像源安装失败，尝试使用官方 PyPI 源安装 ...
  "%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt
)
if errorlevel 1 (
  echo [错误] 依赖安装失败，请检查网络后重试。
  pause
  exit /b 1
)

:RUN_APP
"%VENV_PY%" main.py
if errorlevel 1 pause
