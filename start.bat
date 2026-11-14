@echo off
setlocal
cd /d "%~dp0"

echo ======================================================================
echo Starting Multimodal Media Assessment Services
echo ======================================================================

if not exist "%~dp0venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run setup.bat first.
    exit /b 1
)

echo [1/3] Starting FastAPI backend service on port 8000...
start "FastAPI Service" "%~dp0venv\Scripts\python.exe" -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

echo [2/3] Waiting for API warmup...
ping 127.0.0.1 -n 3 >nul

echo [3/3] Starting Streamlit interface on port 8501...
start "Streamlit UI" "%~dp0venv\Scripts\python.exe" -m streamlit run src\api\app.py --server.port 8501

echo Opening browser at http://localhost:8501 ...
start http://localhost:8501

echo ======================================================================
echo Services launched in separate windows.
echo - FastAPI Docs: http://127.0.0.1:8000/docs
echo - Streamlit UI:  http://localhost:8501
echo ======================================================================
