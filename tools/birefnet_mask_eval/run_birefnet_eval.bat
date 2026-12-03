@echo off
setlocal
set VENV_PY=%~dp0.venv\Scripts\python.exe
if not exist "%VENV_PY%" (
  echo Missing .venv at %~dp0.venv. See README.md for setup.
  pause
  exit /b 1
)

start "BiRefNet Mask Eval Studio" /MIN cmd /c ""%VENV_PY%" "%~dp0server.py""
timeout /t 2 >nul
start http://127.0.0.1:8767
endlocal
