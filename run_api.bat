@echo off
echo ========================================================
echo Starting Multimodal Deepfake Detector FastAPI Service
echo ========================================================
cd /d "%~dp0"
set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment python not found at: %PYTHON_EXE%
    pause
    exit /b 1
)

"%PYTHON_EXE%" src\startup_check.py
if errorlevel 1 (
    echo [ERROR] Startup self-check failed. Exiting.
    pause
    exit /b 1
)

echo Starting Uvicorn API on port 8000...
"%PYTHON_EXE%" -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
