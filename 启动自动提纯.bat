@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
if not exist "python\python.exe" (
    echo Missing bundled python\python.exe
    pause
    exit /b 1
)
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "HF_HUB_OFFLINE=1"
set "PATH=%~dp0models\ffmpeg\bin;%PATH%"
if exist "python\ase-lite.txt" (
    "python\python.exe" -B -X utf8 -m A_coreUtils.runtime py_video
    if errorlevel 1 (
        "python\python.exe" -u -X utf8 -m A_coreUtils.model_check_app --open-browser --select py_video
        if errorlevel 1 pause
        exit /b
    )
)
"%~dp0python\python.exe" -X utf8 "%~dp0pipeline_app.py" %*
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" pause
exit /b %rc%
