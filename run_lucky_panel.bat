@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 goto python_not_found

py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 goto python_version

if not exist ".venv\Scripts\python.exe" (
    echo Creating a local Python environment...
    py -3 -m venv .venv
    if errorlevel 1 goto setup_failed
)

echo Checking required packages...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto setup_failed

echo Starting Lucky Panel Live Solver...
".venv\Scripts\python.exe" lucky_panel_solver.py
if errorlevel 1 goto app_failed
exit /b 0

:python_not_found
echo Python 3 was not found. Install Python 3.10 or later, including the Python Launcher, then try again.
pause
exit /b 1

:python_version
echo Python 3.10 or later is required. Install a supported version, then try again.
pause
exit /b 1

:setup_failed
echo Setup failed. Check your internet connection and Python installation, then run this file again.
pause
exit /b 1

:app_failed
echo The app exited with an error. Check the message above.
pause
exit /b 1
