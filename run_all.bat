@echo off
echo ========================================================
echo Launching Multimodal Deepfake Detector (API + UI)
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

echo Starting FastAPI Backend in separate window...
start "Deepfake API (FastAPI)" cmd /k "cd /d ""%~dp0"" && call venv\Scripts\activate.bat && python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000"

echo Waiting 5 seconds for API to warm up...
ping 127.0.0.1 -n 6 > nul

echo Starting Streamlit Dashboard in separate window...
start "Deepfake Dashboard (Streamlit)" cmd /k "cd /d ""%~dp0"" && call venv\Scripts\activate.bat && python -m streamlit run src\api\app.py"

echo ========================================================
echo Services launched!
echo API:       http://localhost:8000
echo Dashboard: http://localhost:8501
echo ========================================================
