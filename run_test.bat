@echo off
rem Offline test mode: redraws the original text in brackets instead of translating it.
rem Use it to check erasing, placement and styling without sending anything to Google.
set "VENV=%LOCALAPPDATA%\screen-translator\venv"
if not exist "%VENV%\Scripts\pythonw.exe" (
    echo Virtual environment not found. Run setup.bat first.
    pause
    exit /b 1
)
cd /d "%~dp0"
set "SCREEN_TRANSLATOR_ENGINE=echo"
start "" "%VENV%\Scripts\pythonw.exe" -m screen_translator
