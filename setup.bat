@echo off
setlocal
rem Create the virtual environment (outside OneDrive so it is not synced) and install dependencies.
set "VENV=%LOCALAPPDATA%\screen-translator\venv"
rem 64-bit Python 3.10 to 3.14: the versions all dependencies (onnxruntime, PySide6, ...) publish Windows packages for.
set "CHECK=import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 14) and sys.maxsize > 2**32))"

if not exist "%VENV%\Scripts\python.exe" goto :create
"%VENV%\Scripts\python.exe" -c "%CHECK%" >nul 2>nul && goto :install
echo The environment in %VENV% uses an unsupported Python version. Rebuilding it...
rmdir /s /q "%VENV%"
if exist "%VENV%" goto :error

:create
call :findpy
if not defined PY goto :nopython
echo Creating virtual environment in %VENV% with %PY% ...
%PY% -m venv "%VENV%" || goto :error

:install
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

:findpy
rem Newest supported version through the py launcher, else python on PATH.
set "PY="
where py >nul 2>nul || goto :findpy_path
for %%v in (3.14 3.13 3.12 3.11 3.10) do (
    if not defined PY (
        py -%%v -c "%CHECK%" >nul 2>nul && set "PY=py -%%v"
    )
)
if defined PY exit /b 0
:findpy_path
python -c "%CHECK%" >nul 2>nul && set "PY=python"
exit /b 0

:nopython
echo.
echo 64-bit Python 3.10 - 3.14 was not found.
echo Newer Python versions such as 3.15 are not supported yet: onnxruntime has no packages for them.
echo Install Python 3.14 (64-bit) from https://www.python.org/downloads/ and run setup.bat again.
echo Other Python versions can stay installed.
pause
exit /b 1

:error
echo Setup failed.
pause
exit /b 1
