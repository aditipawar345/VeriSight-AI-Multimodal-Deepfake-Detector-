"""
FastAPI Service (Thin Wrapper over src.pipeline.predict).

Endpoints:
  GET  /health  -> Healthcheck & model metadata summary from final_model_meta.json
  POST /predict -> Accepts .mp4 upload (<=200MB), invokes predict(temp_file),
                   guarantees temp file cleanup, and returns structured schema.
"""

import os
import sys
import json
import tempfile
import shutil
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.config import FINAL_META_PATH
from src.pipeline.predict import predict, get_loaded_models

# Load models and meta at startup
print("Initializing FastAPI Media Assessment Service...")
try:
    get_loaded_models()
    print("Core models and pipeline initialized successfully.")
except Exception as e:
    print(f"WARNING: Pipeline warmup delayed or encountered: {e}")

app = FastAPI(
    title="Multimodal Media Assessment API",
    description="API for multimodal media assessment using acoustics, kinematics, and linguistics.",
    version="6.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB limit

@app.get("/health")
def health():
    meta = {}
    if os.path.exists(FINAL_META_PATH):
        try:
            with open(FINAL_META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            pass
    return {
        "status": "ok",
        "service": "media-assessment-service",
        "model_version": meta.get("model_version", "6.0-standardized"),
        "features_active": meta.get("features", {}).get("selected_feature_count", 48),
        "decision_threshold": meta.get("decision_policy", {}).get("optimal_threshold", 0.50),
        "disclaimer": "This shows what the model used, not what is true about this video. Not checked: audio-visual sync, generator identity, image-only edits, footage without a visible speaking face."
    }

@app.post("/predict")
async def api_predict(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".mp4"):
        raise HTTPException(
            status_code=422,
            detail="Unsupported file format: Only .mp4 video files are accepted."
        )

    tmp_dir = tempfile.mkdtemp(prefix="api_upload_")
    saved_path = os.path.join(tmp_dir, "upload.mp4")

    try:
        bytes_read = 0
        with open(saved_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):  # 1MB chunks
                bytes_read += len(chunk)
                if bytes_read > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Video file exceeds 200MB size limit."
                    )
                f.write(chunk)

        if bytes_read == 0:
            raise HTTPException(
                status_code=422,
                detail="Empty file uploaded. Please upload a valid MP4 video."
            )

        try:
            res = predict(saved_path)
            return res
        except (ValueError, RuntimeError) as e:
            raise HTTPException(
                status_code=422,
                detail=f"Corrupt or unreadable video: {str(e)}"
            )
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Inference pipeline error: {str(e)}"
            )

    finally:
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
