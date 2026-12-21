@echo off
rem Create the virtual environment (outside OneDrive so it is not synced) and install dependencies.
set "VENV=%LOCALAPPDATA%\screen-translator\venv"
where py >nul 2>nul
if %errorlevel%==0 (set "PY=py -3") else (set "PY=python")
if not exist "%VENV%\Scripts\python.exe" (
    echo Creating virtual environment in %VENV% ...
    %PY% -m venv "%VENV%" || goto :error
)
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip || goto :error
"%VENV%\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt" || goto :error
echo.
echo Downloading the offline translation model (only needed once)...
pushd "%~dp0"
"%VENV%\Scripts\python.exe" -m screen_translator.models
popd
echo.
echo Done. Start the app with run.bat
pause
exit /b 0
:error
echo Setup failed.
pause
exit /b 1
