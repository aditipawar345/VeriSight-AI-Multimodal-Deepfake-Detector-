# Multimodal Deepfake Detector

An end-to-end multimodal machine learning system for detecting synthetic and manipulated talking-head video clips.

The system analyzes three synchronized modalities:
1. **Audio Acoustics (32 features)**: MFCCs 0-12 (mean & std), spectral centroid, zero-crossing rate, and RMS energy to catch voice synthesis and cloning artifacts.
2. **Video Kinematics (8 features)**: MediaPipe FaceLandmarker lip aspect ratio (MAR) distributions, temporal frame difference velocity, and lip jitter kinematics.
3. **Transcript NLP (8 features)**: Whisper automatic speech transcription lexical diversity, word counts, character entropy, and punctuation/digit patterns.

Predictions are fused using a calibrated **Random Forest ensemble (48 features)** trained on both historical benchmarks (*FakeAVCeleb*) and modern 2024-2026 diffusion/avatar generators (*TalkingHeadBench*, *CelebV-HQ*), standardized to 256x256 25fps CFR H.264 with 16kHz mono audio normalization.

---

## Architecture Overview

```
[Uploaded .mp4]
       │
       ▼
[Standardization Preprocessor (src/pipeline/preprocess.py)]
   ├─ Resolution: 256x256 CFR 25fps (libx264, CRF 23, yuv420p)
   └─ Audio: 16 kHz Mono, EBU R128 Loudness Normalization
       │
       ├─────────────────────────┬─────────────────────────┐
       ▼                         ▼                         ▼
[Audio Feature Extraction]   [Video Feature Extraction]  [Whisper Transcription & NLP]
- 32-dim MFCCs & Spectral   - 8-dim MAR & Lip Jitter   - 8-dim Lexical Diversity & Entropy
       │                         │                         │
       └─────────────────────────┼─────────────────────────┘
                                 ▼
                     [Reliability Audit & Gate]
                     - Face tracked in >= 50% frames & >= 30 frames
                     - Speech present (non-silent audio)
                     - Non-empty speech transcript
                                 │
                     ┌───────────┴───────────┐
                  (Passes)                (Fails)
                     │                       │
                     ▼                       ▼
      [48-dim Fusion Classifier]       [Inconclusive]
      - Probability: P(fake)           (Explicit warning emitted)
                     │
      ┌──────────────┴──────────────┐
  P > 0.64      0.44 <= P <= 0.64   P < 0.44
     │                 │               │
     ▼                 ▼               ▼
[LIKELY FAKE]   [INCONCLUSIVE]   [LIKELY REAL]
```

---

## Fresh-Machine Setup

### Prerequisites
- Windows 10/11 (or Linux/macOS)
- Python 3.10, 3.11, or 3.12
- Internet access for downloading Whisper weights on first run

### Quick Setup

```powershell
# 1. Clone repository
git clone <repo-url>
cd deepfake-detector

# 2. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify installation and model assets
python -m src.startup_check
```

---

## Launching the Product

You can launch the complete end-to-end product with one command:

### 1-Click Launch (Both API and Streamlit UI)
Double-click `run_all.bat` or run in terminal:
```cmd
run_all.bat
```
This performs a startup self-check, launches the FastAPI service on `http://localhost:8000`, and opens the Streamlit frontend on `http://localhost:8501`.

### Individual Launch Scripts
- **API Backend**: `run_api.bat` (serves FastAPI at `http://localhost:8000`)
- **Dashboard Frontend**: `run_dashboard.bat` (serves Streamlit UI at `http://localhost:8501`)

---

## API Usage

### Endpoints

#### `GET /health`
Returns service status and full model metadata from `models/final_model_meta.json`.
```json
{
  "status": "ok",
  "service": "deepfake-detector",
  "model_version": "5.0-standardized-production",
  "features_active": 48,
  "decision_threshold": 0.54,
  "abstain_margin": 0.1
}
```

#### `POST /predict`
Uploads an MP4 video clip (limit: 200MB) for inference:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -F "file=@sample_video.mp4;type=video/mp4"
```

Response schema:
```json
{
  "verdict": "likely_fake",
  "p_fake": 0.78,
  "per_modality_scores": {
    "audio_p_fake": 0.81,
    "video_p_fake": 0.69,
    "text_p_fake": 0.52
  },
  "reliability": {
    "face_tracked_ratio": 0.98,
    "frames_analyzed": 125,
    "frames_with_face": 123,
    "has_speech": true,
    "duration_s": 5.0,
    "is_reliable": true
  },
  "reasons": [
    "multimodal fusion score (78.0%) exceeded fake threshold (54.0%)"
  ],
  "transcript": "Hello, this is a test clip.",
  "timings_s": {
    "normalization_s": 1.2,
    "audio_extraction_s": 0.4,
    "video_kinematics_s": 5.1,
    "transcription_nlp_s": 3.8,
    "model_inference_s": 0.002,
    "total_pipeline_s": 10.5
  },
  "model_version": "5.0-standardized-production",
  "limitations": [...]
}
```

---

## CLI Inference

You can run direct inference from the command line:
```powershell
python -m src.pipeline.predict path/to/video.mp4
```

---

## Automated Verification & Test Suite

Run the full automated test suite using `unittest`:
```powershell
# 1. Test Feature Parity against stored dataset values
python -m unittest tests.test_parity -v

# 2. Test Production Smoke & Edge Cases (real, fake, silent, corrupt)
python -m unittest tests.test_smoke -v
```

---

## Empirical Benchmark & Validation Summary

| Benchmark | Value | Note |
|---|---|---|
| **5-Fold Stratified CV Accuracy** | **66.47% (±6.06%)** | Evaluated on 170 standardized clips |
| **LOGO Balanced Accuracy** | **72.02%** | Leave-One-Generator-Out evaluation |
| **Modern Real Accuracy** | **100.0%** | Zero false positives on held-out modern real clips |
| **Modern Unseen Fake Recall** | **56.0%** (95% Wilson CI: [37.1%, 73.3%]) | Evaluated across 6 modern generator families |
| **Decision Policy** | Optimal Threshold: `0.54`, Abstain Margin: `±0.10` | Inconclusive Band: `[0.44, 0.64]` |
