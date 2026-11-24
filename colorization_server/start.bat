@echo off
rem Unified colorization service launcher: venv bootstrap on first run,
rem then run.py (ComfyUI is supervised as its child). Phone + studio on LAN.
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :run

echo [setup] creating .venv and installing requirements (first run only)...
where py >nul 2>nul && (py -3.11 -m venv .venv) || (python -m venv .venv)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo [setup] dependency install failed - see output above.
    exit /b 1
)

:run
".venv\Scripts\python.exe" run.py --lan %*
