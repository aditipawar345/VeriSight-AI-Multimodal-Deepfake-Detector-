@echo off
echo Starting VeriSight AI Backend API Service...
if exist "C:\deepfake-detector\run_api.bat" (
    call "C:\deepfake-detector\run_api.bat"
) else (
    echo [ERROR] Backend not found at C:\deepfake-detector\run_api.bat
    pause
)
