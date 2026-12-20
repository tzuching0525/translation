@echo off
rem Start Screen Translator without a console window.
rem Uses the venv created by setup.bat (kept outside OneDrive on purpose).
set "VENV=%LOCALAPPDATA%\screen-translator\venv"
if not exist "%VENV%\Scripts\pythonw.exe" (
    echo Virtual environment not found. Run setup.bat first.
    pause
    exit /b 1
)
cd /d "%~dp0"
start "" "%VENV%\Scripts\pythonw.exe" -m screen_translator
