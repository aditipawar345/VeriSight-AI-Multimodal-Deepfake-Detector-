"""
Startup verification and self-check script.
Validates environment, weights, ffmpeg discovery, and core models.
"""

import sys
import os
from pathlib import Path

# Add project root to sys.path if invoked directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def run_self_check():
    print("=" * 60)
    print("Running Multimodal Deepfake Detector Startup Self-Check...")
    print("=" * 60)

    # 1. Python version
    py_ver = sys.version_info
    print(f"[OK] Python version: {py_ver.major}.{py_ver.minor}.{py_ver.micro}")
    if py_ver < (3, 10):
        print("[FAIL] Python 3.10+ required.")
        return False

    # 2. Check config & paths
    try:
        from src.config import (
            ROOT_DIR, FINAL_MODEL_PATH, FINAL_META_PATH,
            FACE_LANDMARKER_PATH, get_ffmpeg_binary
        )
        print(f"[OK] Project root: {ROOT_DIR}")
    except Exception as e:
        print(f"[FAIL] Config import error: {e}")
        return False

    # 3. Model files
    if not FINAL_MODEL_PATH.exists():
        print(f"[FAIL] Missing model file: {FINAL_MODEL_PATH}")
        return False
    print(f"[OK] Final model checkpoint located: {FINAL_MODEL_PATH.name}")

    if not FINAL_META_PATH.exists():
        print(f"[FAIL] Missing metadata file: {FINAL_META_PATH}")
        return False
    print(f"[OK] Final model metadata located: {FINAL_META_PATH.name}")

    if not FACE_LANDMARKER_PATH.exists():
        print(f"[FAIL] Missing MediaPipe face landmarker task: {FACE_LANDMARKER_PATH}")
        return False
    print(f"[OK] MediaPipe Landmarker task located: {FACE_LANDMARKER_PATH.name}")

    # 4. FFmpeg discovery
    try:
        ffmpeg_bin = get_ffmpeg_binary()
        print(f"[OK] FFmpeg executable resolved: {ffmpeg_bin}")
    except Exception as e:
        print(f"[FAIL] FFmpeg resolution failed: {e}")
        return False

    # 5. Core pipeline warmup
    try:
        from src.pipeline.predict import get_loaded_models
        model, meta, whisper_model, audio_clf, video_clf, text_clf, syncnet_extractor = get_loaded_models()
        print(f"[OK] Final fusion model initialized ({len(meta['features']['feature_names'])} features).")
        print(f"[OK] Decision threshold: {meta['decision_policy']['optimal_threshold']:.2f} (+/- {meta['decision_policy']['abstain_margin']:.2f} abstain band).")
        print(f"[OK] Whisper speech model initialized: {whisper_model.__class__.__name__}")
        print(f"[OK] SyncNet audio-visual model initialized: {'Ready' if syncnet_extractor else 'None'}")
    except Exception as e:
        print(f"[FAIL] Model warmup failed: {e}")
        return False

    print("=" * 60)
    print("ALL STARTUP CHECKS PASSED. Ready for API and Dashboard.")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = run_self_check()
    sys.exit(0 if success else 1)
