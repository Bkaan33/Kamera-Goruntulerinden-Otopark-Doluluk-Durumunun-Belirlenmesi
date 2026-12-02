@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Kurulum henuz yapilmamis, kurulum.bat baslatiliyor...
    call "%~dp0kurulum.bat"
    exit /b
)
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" app.py
) else (
    ".venv\Scripts\python.exe" app.py
)
