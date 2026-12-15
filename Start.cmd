@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" studio\studio.py
) else if exist "C:\Syen_590D\.venv_litert\Scripts\python.exe" (
    "C:\Syen_590D\.venv_litert\Scripts\python.exe" studio\studio.py
) else (
    python studio\studio.py
)
pause
