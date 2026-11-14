"""
Centralized Configuration and Path Management.
Provides root-relative paths for portable execution across environments.
"""

import os
from pathlib import Path
import imageio_ffmpeg

# Project Root (directory containing src/, data/, models/)
ROOT_DIR = Path(__file__).resolve().parent.parent

# Data Directories
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
TRANSCODED_DIR = DATA_DIR / "transcoded"
MODERN_DIR = DATA_DIR / "modern"
AUDIT_DIR = DATA_DIR / "audit"

# Model Paths
FACE_LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"
FINAL_MODEL_PATH = MODELS_DIR / "final_model.joblib"
FINAL_META_PATH = MODELS_DIR / "final_model_meta.json"

# Unimodal baseline models (for per-modality scoring)
AUDIO_MODEL_PATH = MODELS_DIR / "audio_classifier.joblib"
VIDEO_MODEL_PATH = MODELS_DIR / "video_av_classifier.joblib"
TEXT_MODEL_PATH = MODELS_DIR / "text_classifier.joblib"

# Preprocessing Specs
VIDEO_TARGET_RES = (256, 256)
VIDEO_TARGET_FPS = 25.0
AUDIO_TARGET_SR = 16000

def get_ffmpeg_binary():
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    if not exe or not os.path.exists(exe):
        raise RuntimeError("FFmpeg executable could not be located via imageio_ffmpeg.")
    return exe
