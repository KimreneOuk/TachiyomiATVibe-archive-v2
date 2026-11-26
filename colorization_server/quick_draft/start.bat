@echo off
rem Quick draft GUI: plain MCV2 drafts for pages you pick, saved to your Downloads folder.
rem Loopback only; it does not need the main service (run.py) or ComfyUI.
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
    echo [quick draft] .venv is missing - run start.bat once to create it.
    pause
    exit /b 1
)
set PYTHONDONTWRITEBYTECODE=1
".venv\Scripts\python.exe" -B "%~dp0run.py" %*
if errorlevel 1 pause
