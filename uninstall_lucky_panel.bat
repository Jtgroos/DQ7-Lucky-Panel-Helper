@echo off
setlocal
cd /d "%~dp0"

set "APP_ROOT=%~dp0"

if not exist "lucky_panel_solver.py" (
    echo This uninstaller must be run from the Lucky Panel app folder.
    pause
    exit /b 1
)

if exist ".venv\" (
    echo The app's Python packages are isolated in this folder:
    echo %~dp0.venv
    choice /C YN /N /M "Remove this app's .venv? [Y/N] "
    if errorlevel 2 (
        echo Kept .venv.
    ) else (
        if errorlevel 1 (
            rmdir /s /q ".venv"
            if exist ".venv\" (
                echo ERROR: Could not remove .venv. Close the app and try again.
            ) else (
                echo Removed .venv.
            )
        ) else (
            echo Cancelled .venv removal.
        )
    )
) else (
    echo No app-local .venv was found.
)

if not defined USERPROFILE (
    echo ERROR: USERPROFILE is not defined. Skipped saved-data cleanup.
    goto after_saved_data
)
set "APP_DATA_DIR=%USERPROFILE%\AppData\Local\LuckyPanelSolver"

set "HAS_SAVED_DATA="
if exist "%APP_DATA_DIR%\card_library.npz" set "HAS_SAVED_DATA=1"
if exist "%APP_DATA_DIR%\special_templates.npz" set "HAS_SAVED_DATA=1"

if defined HAS_SAVED_DATA (
    echo.
    echo The following local app data may exist:
    if exist "%APP_DATA_DIR%\card_library.npz" echo   card_library.npz
    if exist "%APP_DATA_DIR%\special_templates.npz" echo   special_templates.npz
    choice /C YN /N /M "Permanently remove these saved files? [Y/N] "
    if errorlevel 2 (
        echo Kept saved app data.
    ) else (
        if errorlevel 1 (
            if exist "%APP_DATA_DIR%\card_library.npz" del /f /q "%APP_DATA_DIR%\card_library.npz"
            if exist "%APP_DATA_DIR%\special_templates.npz" del /f /q "%APP_DATA_DIR%\special_templates.npz"
            if exist "%APP_DATA_DIR%\card_library.npz" (
                echo ERROR: card_library.npz could not be removed.
            ) else (
                echo Removed card_library.npz, if it existed.
            )
            if exist "%APP_DATA_DIR%\special_templates.npz" (
                echo ERROR: special_templates.npz could not be removed.
            ) else (
                echo Removed special_templates.npz, if it existed.
            )
        ) else (
            echo Cancelled saved-data removal.
        )
    )
) else (
    echo No saved card data was found.
)

:after_saved_data
echo.
echo System Python was installed separately and has been left installed.
echo.
call :check_app_folder
if errorlevel 1 (
    echo The app files remain in this folder. Delete it manually if desired.
    pause
    exit /b 0
)

choice /C YN /N /M "Remove this entire extracted app folder? This cannot be undone. [Y/N] "
if errorlevel 2 (
    echo Kept the app files.
    pause
    exit /b 0
)

if not errorlevel 1 (
    echo Cancelled app-folder removal.
    pause
    exit /b 0
)

set "LP_DELETE_TARGET=%APP_ROOT_NO_SLASH%"
cd /d "%TEMP%"
start "" powershell.exe -NoProfile -Command "Start-Sleep -Seconds 2; try { Remove-Item -LiteralPath $env:LP_DELETE_TARGET -Recurse -Force -ErrorAction Stop; Write-Host 'Application folder deleted.' } catch { Write-Host ('Could not delete the application folder: ' + $_.Exception.Message) -ForegroundColor Red }; Read-Host 'Press Enter to close'"
exit /b 0

:check_app_folder
set "APP_ROOT_NO_SLASH=%APP_ROOT:~0,-1%"
for %%I in ("%APP_ROOT_NO_SLASH%") do set "APP_FOLDER_NAME=%%~nxI"

if /I not "%APP_FOLDER_NAME%"=="DQ7-Lucky-Panel-Helper-main" if /I not "%APP_FOLDER_NAME%"=="DQ7-Lucky-Panel-Helper" (
    echo Automatic folder removal is disabled for folder name "%APP_FOLDER_NAME%".
    exit /b 1
)

if exist ".git\" (
    echo Automatic folder removal is disabled for a Git working copy.
    exit /b 1
)

set "UNSAFE_FOLDER="
for /f "delims=" %%E in ('dir /b /a') do (
    if /I not "%%E"==".gitignore" if /I not "%%E"=="README.md" if /I not "%%E"=="lucky_panel_app.py" if /I not "%%E"=="lucky_panel_solver.py" if /I not "%%E"=="requirements.txt" if /I not "%%E"=="run_lucky_panel.bat" if /I not "%%E"=="uninstall_lucky_panel.bat" if /I not "%%E"=="tests" if /I not "%%E"==".venv" if /I not "%%E"=="__pycache__" set "UNSAFE_FOLDER=1"
)

if exist "tests\" (
    for /f "delims=" %%E in ('dir /b /a "tests"') do (
        if /I not "%%E"=="test_lucky_panel_solver.py" set "UNSAFE_FOLDER=1"
    )
)

if exist "__pycache__\" (
    for /f "delims=" %%E in ('dir /b /ad "__pycache__"') do set "UNSAFE_FOLDER=1"
    for /f "delims=" %%E in ('dir /b /a-d "__pycache__"') do (
        if /I not "%%~xE"==".pyc" set "UNSAFE_FOLDER=1"
    )
)

if defined UNSAFE_FOLDER (
    echo Automatic folder removal is disabled because this folder contains unrecognized files.
    exit /b 1
)

exit /b 0
