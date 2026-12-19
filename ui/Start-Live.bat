@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt ultralytics==8.4.249 || (pause & exit /b 1)
echo Open http://127.0.0.1:5055
.venv\Scripts\python.exe app.py
pause
