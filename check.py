"""
check.py - System & Environment Integrity Checker.

Checks:
  1. Project root directory resolution
  2. Python version (>= 3.10)
  3. Frozen model SHA-256 vs expected hash
  4. Active feature count from metadata (50 features)
  5. Frozen decision threshold from metadata (0.50)
  6. FFmpeg binary location from imageio-ffmpeg
  7. MediaPipe face landmarker presence
  8. Whisper base model cache status

Prints exact remediation steps for any failure. Exits non-zero on error.
"""

import os
import sys
import json
import hashlib
from pathlib import Path

EXPECTED_MODEL_HASH = "5fcdaeaedf1290dab7da7f93e9db0735cbd36f133cd9a4e370bfb0831aa6960c"
EXPECTED_FEATURE_COUNT = 50
EXPECTED_THRESHOLD = 0.50


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    root_dir = Path(__file__).resolve().parent
    errors = []

    print("=" * 72)
    print("Multimodal Deepfake Detector - System & Environment Integrity Check")
    print("=" * 72)

    # 1. Project Root
    print(f"1. Project Root:         {root_dir}")
    if not (root_dir / "models").exists() or not (root_dir / "src").exists():
        errors.append((
            "Project root appears invalid: 'models' or 'src' directory missing.",
            f"Fix: Run check.py from the confirmed project root containing 'models/' and 'src/'."
        ))

    # 2. Python Version
    py_ver = sys.version.split()[0]
    print(f"2. Python Version:        {py_ver} ({sys.executable})")
    if sys.version_info < (3, 10):
        errors.append((
            f"Python version {py_ver} is unsupported. Python >= 3.10 is required.",
            "Fix: Install Python 3.10 or higher from https://www.python.org/downloads/ and recreate venv: python -m venv venv"
        ))

    # 3. Model Hash
    model_path = root_dir / "models" / "final_model.joblib"
    if not model_path.exists():
        print(f"3. Model Hash:           [NOT FOUND] {model_path}")
        errors.append((
            f"Model file missing at: {model_path}",
            "Fix: Restore models/final_model.joblib from repository or backup archive."
        ))
    else:
        model_hash = compute_sha256(model_path).lower()
        print(f"3. Model Hash:           {model_hash}")
        print(f"   Expected Hash:        {EXPECTED_MODEL_HASH}")
        if model_hash != EXPECTED_MODEL_HASH.lower():
            errors.append((
                f"Model hash mismatch: {model_hash} != {EXPECTED_MODEL_HASH}",
                f"Fix: Restore models/final_model.joblib to matching SHA-256 {EXPECTED_MODEL_HASH}."
            ))

    # 4 & 5. Feature Count and Threshold from Metadata
    meta_path = root_dir / "models" / "final_model_meta.json"
    if not meta_path.exists():
        print(f"4. Feature Count:        [NOT FOUND] {meta_path}")
        print(f"5. Decision Threshold:   [NOT FOUND] {meta_path}")
        errors.append((
            f"Metadata file missing at: {meta_path}",
            "Fix: Restore models/final_model_meta.json from repository or backup archive."
        ))
    else:
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            feat_count = meta.get("features", {}).get("selected_feature_count")
            feat_list = meta.get("features", {}).get("feature_names", [])
            print(f"4. Feature Count:        {feat_count} (names list: {len(feat_list)})")
            if feat_count != EXPECTED_FEATURE_COUNT or len(feat_list) != EXPECTED_FEATURE_COUNT:
                errors.append((
                    f"Feature count mismatch: got {feat_count} (list: {len(feat_list)}), expected {EXPECTED_FEATURE_COUNT}.",
                    f"Fix: Update models/final_model_meta.json to specify exact {EXPECTED_FEATURE_COUNT} features."
                ))

            threshold = meta.get("decision_policy", {}).get("optimal_threshold")
            print(f"5. Decision Threshold:   {threshold:.2f}")
            if threshold is None or abs(float(threshold) - EXPECTED_THRESHOLD) > 1e-6:
                errors.append((
                    f"Threshold mismatch: got {threshold}, expected {EXPECTED_THRESHOLD:.2f}.",
                    f"Fix: Set 'decision_policy.optimal_threshold': {EXPECTED_THRESHOLD} in models/final_model_meta.json."
                ))
        except Exception as e:
            errors.append((
                f"Failed to parse metadata JSON: {e}",
                "Fix: Re-check JSON syntax in models/final_model_meta.json."
            ))

    # 6. FFmpeg Path from imageio-ffmpeg
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if ffmpeg_exe and os.path.exists(ffmpeg_exe):
            print(f"6. FFmpeg Binary:        {ffmpeg_exe} (OK)")
        else:
            print(f"6. FFmpeg Binary:        [NOT FOUND] {ffmpeg_exe}")
            errors.append((
                f"FFmpeg binary path returned by imageio-ffmpeg does not exist: {ffmpeg_exe}",
                "Fix: Run 'venv\\Scripts\\python -m pip install --force-reinstall imageio-ffmpeg'."
            ))
    except ImportError:
        print("6. FFmpeg Binary:        [IMPORT ERROR] imageio-ffmpeg not installed")
        errors.append((
            "imageio-ffmpeg module is not installed.",
            "Fix: Run 'venv\\Scripts\\python -m pip install imageio-ffmpeg'."
        ))

    # 7. MediaPipe Model Presence
    landmarker_path = root_dir / "models" / "face_landmarker.task"
    if landmarker_path.exists() and landmarker_path.stat().st_size > 0:
        lm_size = landmarker_path.stat().st_size
        print(f"7. MediaPipe Model:      {landmarker_path} ({lm_size:,} bytes, OK)")
    else:
        print(f"7. MediaPipe Model:      [NOT FOUND] {landmarker_path}")
        errors.append((
            f"MediaPipe face_landmarker.task missing at: {landmarker_path}",
            "Fix: Download from https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task to models/face_landmarker.task (or run setup.bat)."
        ))

    # 8. Whisper Base Model Cached
    cache_root = os.getenv("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache", "whisper"))
    whisper_base_path = Path(cache_root) / "base.pt"
    if whisper_base_path.exists() and whisper_base_path.stat().st_size > 0:
        wb_size = whisper_base_path.stat().st_size
        print(f"8. Whisper Base Model:   {whisper_base_path} ({wb_size:,} bytes, OK)")
    else:
        print(f"8. Whisper Base Model:   [NOT CACHED] {whisper_base_path}")
        errors.append((
            f"Whisper base model not cached at: {whisper_base_path}",
            "Fix: Run 'venv\\Scripts\\python -c \"import whisper; whisper.load_model('base')\"' to cache model weights."
        ))

    print("=" * 72)
    if errors:
        print(f"INTEGRITY CHECK FAILED: {len(errors)} error(s) detected.\n")
        for i, (err, fix) in enumerate(errors, 1):
            print(f"[{i}] ERROR: {err}")
            print(f"    {fix}\n")
        sys.exit(1)
    else:
        print("INTEGRITY CHECK PASSED: All environment, model, and system checks OK.")
        print("=" * 72)
        sys.exit(0)


if __name__ == "__main__":
    main()
