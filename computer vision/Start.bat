@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || py -3.11 -m venv .venv || python -m venv .venv || goto fail
)
if not exist ".venv\installed" (
  .venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
  echo installed > .venv\installed
)
start "" /b cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:5052"
.venv\Scripts\python.exe app.py
:fail
pause
