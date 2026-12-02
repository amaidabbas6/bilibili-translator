@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo First run: creating environment and installing free components...
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install --retries 10 -r requirements.txt
)
start "" .venv\Scripts\pythonw.exe main.py
