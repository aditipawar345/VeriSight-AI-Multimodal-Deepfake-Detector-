@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"
echo ======================================================================
echo Multimodal Deepfake Detector - Clean Setup
echo ======================================================================

:: 1. Check or create virtual environment
if not exist "%~dp0venv\Scripts\python.exe" (
    echo [1/4] Virtual environment missing. Creating venv with python -m venv venv...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment. Ensure Python ^>= 3.10 is installed.
        exit /b 1
    )
    echo [1/4] Virtual environment created successfully.
) else (
    echo [1/4] Virtual environment already exists at .\venv.
)

:: 2. Install requirements.txt
echo [2/4] Installing dependencies from requirements.txt...
"%~dp0venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    exit /b 1
)

:: 3. Download MediaPipe face landmarker task and record SHA-256 in models\weights_manifest.json
echo [3/4] Ensuring MediaPipe face landmarker task model and recording manifest...
"%~dp0venv\Scripts\python.exe" -c "import urllib.request, hashlib, json, os; p='models/face_landmarker.task'; os.makedirs('models', exist_ok=True); (os.path.exists(p) and os.path.getsize(p) > 0) or (print('Downloading MediaPipe model...'), urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', p)); h=hashlib.sha256(open(p,'rb').read()).hexdigest(); json.dump({'face_landmarker.task': {'url': 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', 'sha256': h, 'license': 'Apache-2.0'}}, open('models/weights_manifest.json','w',encoding='utf-8'), indent=2); print('Recorded models/face_landmarker.task SHA-256:', h)"
if errorlevel 1 (
    echo [ERROR] MediaPipe download or manifest generation failed.
    exit /b 1
)

:: 4. Run system integrity check
echo [4/4] Running system and environment verification check.py...
"%~dp0venv\Scripts\python.exe" check.py
if errorlevel 1 (
    echo [ERROR] Verification failed.
    exit /b 1
)

echo ======================================================================
echo Setup completed successfully!
echo ======================================================================
