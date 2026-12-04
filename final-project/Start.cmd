@echo off
if "%~1"=="" goto shell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" %*
exit /b %errorlevel%
:shell
powershell.exe -NoProfile -ExecutionPolicy Bypass -NoExit -File "%~dp0scripts\run.ps1"
exit /b
