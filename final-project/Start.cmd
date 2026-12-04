@echo off
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "UV_CACHE_DIR=%CD%\.uv-cache"
set "TEMP=%CD%\.runtime\temp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
set "PROJECT_UV=%LOCALAPPDATA%\Programs\uv\uv.exe"
if not exist "%PROJECT_UV%" set "PROJECT_UV=%USERPROFILE%\.local\bin\uv.exe"
if not exist "%PROJECT_UV%" (
  echo Install uv: https://docs.astral.sh/uv/getting-started/installation/
  pause
  exit /b 1
)
"%PROJECT_UV%" sync --locked
if errorlevel 1 exit /b 1
"%PROJECT_UV%" run --locked python main.py %*
if "%~1"=="" pause
