@echo off
echo ========================================================
echo Starting Multimodal Deepfake Detector Streamlit UI
echo ========================================================
cd /d "%~dp0"
set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment python not found at: %PYTHON_EXE%
    pause
    exit /b 1
)

echo Launching Streamlit on port 8501...
"%PYTHON_EXE%" -m streamlit run src\api\app.py
