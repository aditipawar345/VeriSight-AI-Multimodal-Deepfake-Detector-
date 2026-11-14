@echo off
setlocal
cd /d "%~dp0"

if "%~1"=="" (
    echo Usage: run_batch.bat ^<path_to_folder_of_mp4_files^> [batch_id]
    echo.
    echo Example:
    echo   run_batch.bat C:\path\to\videos
    echo   run_batch.bat C:\path\to\videos batch_run_01
    exit /b 1
)

if not exist "%~dp0venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run setup.bat first.
    exit /b 1
)

set INPUT_DIR=%~1
set BATCH_ID=%~2

if not exist "%INPUT_DIR%" (
    echo [ERROR] Input folder does not exist: %INPUT_DIR%
    exit /b 1
)

if "%BATCH_ID%"=="" (
    "%~dp0venv\Scripts\python.exe" -m src.pipeline.batch "%INPUT_DIR%"
) else (
    "%~dp0venv\Scripts\python.exe" -m src.pipeline.batch "%INPUT_DIR%" --batch-id "%BATCH_ID%"
)
