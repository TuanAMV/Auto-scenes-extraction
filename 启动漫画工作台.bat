@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
if exist "python\ase-lite.txt" (
    "python\python.exe" -B -X utf8 -m A_coreUtils.runtime py_core
    if errorlevel 1 (
        "python\python.exe" -u -X utf8 -m A_coreUtils.model_check_app --open-browser --select py_core
        if errorlevel 1 pause
        exit /b
    )
)
"python\python.exe" -u manga_studio_app.py
pause
