@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not defined MODEL_CHECK_PORT set MODEL_CHECK_PORT=7866
"python\python.exe" -u -m A_coreUtils.model_check_app --open-browser
if errorlevel 1 pause
