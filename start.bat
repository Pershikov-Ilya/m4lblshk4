@echo off
cd /d "%~dp0"
if not exist ".venv-modern\Scripts\python.exe" (
    echo Python environment not found. See README.md
    pause
    exit /b 1
)
".venv-modern\Scripts\python.exe" main.py %*
if errorlevel 1 pause
