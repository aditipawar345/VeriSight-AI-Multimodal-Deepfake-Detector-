# Release Notes: Multimodal Media Assessment Tool (v1.0-final)

**Version:** `v1.0-final`  
**Commit:** `501dae0d61f9347591528668baa48bad60ae1869`  
**Model Status:** Frozen (`models/final_model.joblib`, SHA-256: `5fcdaeaedf1290dab7da7f93e9db0735cbd36f133cd9a4e370bfb0831aa6960c`)  
**Operating Threshold:** Frozen at `0.50` (no threshold search)  

---

## 1. What the Tool Does

The Multimodal Media Assessment Tool is a triage aid for prioritizing video recordings of speaking individuals for human review. It processes short MP4 video files through a standardized pipeline:
1. **Preprocessing & Standardization:** Normalizes inputs to 256x256 resolution at 25 fps constant frame rate (H.264) and 16 kHz mono audio (EBU R128 loudness normalized).
2. **Feature Extraction:** Extracts 48 multimodal features:
   - 32 audio acoustic features (MFCC summary statistics, spectral roll-off, chroma, RMS energy)
   - 8 visual kinematic features (mouth aspect ratio mean, standard deviation, extremes, frame differences, and lip jitter)
   - 8 text NLP features derived from Whisper speech-to-text transcription
3. **Operational Assessment:** Evaluates whether the clip satisfies minimum requirements for scoring (visible face, audio track, minimum speech duration, non-empty transcript).
4. **Scoring:** Applies a frozen Random Forest model (200 trees, balanced class weights) to compute a score between 0.0 and 1.0, and assigns an operational label against the fixed threshold of 0.50.

---

## 2. Installation and Execution

### System Requirements
- Windows 10 / 11 64-bit
- Python 3.11 64-bit
- Minimum 8 GB RAM, multi-core CPU

### Setup (`setup.bat`)
Run unattended from the project root:
```cmd
setup.bat
```
`setup.bat` executes the following:
1. Creates an isolated Python virtual environment (`venv`) if not present.
2. Installs 123 pinned dependencies from `requirements.txt`.
3. Downloads the MediaPipe Face Landmarker model asset to `models/face_landmarker.task` and validates its SHA-256 against `models/weights_manifest.json`.
4. Runs `check.py` to verify environment paths, binary availability, and model integrity.

### Running the Interactive UI & API (`start.bat`)
Launch the service with:
```cmd
start.bat
```
Starts the FastAPI server and serves the web interface at `http://localhost:8000`.

### Running Batch Triage (`run_batch.bat`)
Process an entire folder of MP4 files:
```cmd
run_batch.bat <path_to_folder>
```
Computes the SHA-256 hash of each input, processes temporary copies without altering originals, and writes a ranked triage queue to `results/batches/<batch_id>/queue.csv` and `queue.html`.

---

## 3. Operational Labels

Every clip evaluated by the pipeline receives exactly one label:

- `flagged`: The model score is at or above the decision threshold ($\ge 0.50$). The clip exhibits statistical characteristics resembling manipulation and is flagged for human review.
- `not_flagged`: The model score is below the decision threshold ($< 0.50$).
- `cannot_assess`: The clip fails one or more operational checks and cannot be evaluated. Reasons include:
  - No audio track present
  - No speech detected in audio
  - Speech duration under 3.0 seconds
  - Face tracking succeeded on fewer than 50% of analysed frames
  - Empty speech transcript

### Standing Disclaimer
Appears on every results page, batch queue, and API response:
> *"This shows what the model used, not what is true about this video. Not checked: audio-visual sync, generator identity, image-only edits, footage without a visible speaking face."*

---

## 4. Measured Limits (Present Claims Ledger Rows)

All numbers are drawn directly from `results/phase8/claims_ledger.csv` (rows marked `Present`) and `results/final/threshold_metrics.csv`.

### Out-of-Fold Operating Characteristics at Threshold 0.50 (170 clips, 146 union clusters)
All values represent out-of-fold estimates for the frozen model's behaviour on unseen speakers across 20 random cross-validation seeds (42 to 61):

| Metric | Median across 20 seeds | Range across 20 seeds | Seed 42 Value | Seed 42 95% Cluster-Bootstrap CI (2,000 resamples) |
|---|---|---|---|---|
| **Recall on Fakes (TPR)** | 67.06% | [57.65%, 70.59%] | 70.59% | [60.53%, 80.44%] (n=170) |
| **False-Positive Rate on Reals (FPR)** | 30.00% | [24.71%, 35.29%] | 30.59% | [20.93%, 40.79%] (n=170) |
| **Balanced Accuracy** | 68.24% | [62.35%, 71.76%] | 70.00% | [63.08%, 76.61%] (n=170) |

### Claims Ledger Summary (Present Rows)

| Claim ID | Metric Description | Value | 95% CI / Bounds | Sample Size (n) | Ledger Status |
|---|---|---|---|---|---|
| **CLM-001** | Union-Grouped 5-Fold AUC (seed 42) | 0.7548 | [0.6779, 0.8276] | 170 | Present |
| **CLM-002** | Repeated Union-Grouped AUC Mean +/- SD | 0.7486 | Range [0.6827, 0.7799], SD=0.0228 | 170 | Present |
| **CLM-004** | Triage Recall at 30% Queue Budget | 0.4588 | [0.3570, 0.5642] (Wilson, Seed 42) | 170 | Present |
| **CLM-005** | Reviewed Queue Precision at 30% Budget | 0.7647 | [0.6324, 0.8600] (Wilson, Seed 42) | 51 | Present |
| **CLM-006** | Triage Audio-Fake Recall | 0.7250 | [0.5716, 0.8389] (Wilson, Seed 42) | 40 | Present |
| **CLM-007** | Triage Video-Fake Recall | 0.1000 | [0.0279, 0.3010] (Wilson, Seed 42) | 20 | Present |
| **CLM-008** | Triage Modern-Fake Recall (Seen Generators) | 0.3200 | [0.1720, 0.5159] (Wilson, Seed 42) | 25 | Present |
| **CLM-009** | Triage PPV at 5% Base Rate (Pooled Queue) | 0.1461 | Deterministic Bayes (s=0.4588, f=0.1412) | 170 | Present |
| **CLM-010** | Second-Encode Sensitivity Paired Mean Diff | +0.0087 | [-0.0032, +0.0202] (Bootstrap), SD=0.0325 | 30 | Present |
| **CLM-011** | Real-vs-Real Provenance Balanced Accuracy | 0.6500 | Chance baseline: 0.5000 | 85 | Present |
| **CLM-012** | Nested Feature Selection Accuracy Loss | -1.11 pp | SD=8.09 pp vs 70.00% baseline | 170 | Present |
| **CLM-013** | Speaker Leakage Effect (AUC difference) | +0.0120 | [+0.0025, +0.0233], SD=0.0238 | 170 | Present |

### Re-Encoding Compression Stability (In-Sample Only, Not Accuracy)
Evaluated across 60 clips (20 real, 20 audio-fake, 20 video-fake) over 240 continuous analyses (`results/final/stability.csv`):
- **Video CRF 28 (Audio unchanged):** Flip rate = **0.00%** (0/60, 95% Bootstrap CI: [0.00%, 0.00%]), Median $|\Delta p|$ = **0.0095** (95% Bootstrap CI: [0.0063, 0.0123]).
- **Video CRF 35 (Audio unchanged):** Flip rate = **1.67%** (1/60, 95% Bootstrap CI: [0.00%, 5.00%]), Median $|\Delta p|$ = **0.0202** (95% Bootstrap CI: [0.0127, 0.0249]).
- **Audio 24 kbps AAC mono (Video unchanged):** Flip rate = **5.00%** (3/60, 95% Bootstrap CI: [0.00%, 11.67%]), Median $|\Delta p|$ = **0.0358** (95% Bootstrap CI: [0.0245, 0.0485]).

---

## 5. What Was Not Tested

1. **Text Channel Efficacy:** Pre-registered sensitivity analysis evaluated paired differences between all 48 features and 40 audio+video features (`results/final/text_sensitivity.csv`). The paired AUC difference was $+0.0014 \pm 0.0133$ with a 95% cluster-bootstrap CI of $[-0.0120, +0.0144]$ spanning zero ("no detectable contribution"). The text channel was retained for pipeline compatibility but does not contribute measurable discrimination.
2. **Compression Beyond Stability Checks:** Spatial downscaling (e.g. 480p, 360p, or arbitrary aspect ratio changes), frame-rate decimation, interlacing, and multi-generation social media platform re-encoding (e.g. WhatsApp, Twitter, TikTok) were not tested.
3. **Demographic Group Parity:** Disaggregated performance across gender, age brackets, geographic origin, and ethnic categories was not evaluated for parity or disparate error rates.
4. **SyncNet Audio-Visual Synchronization:** Audio-visual synchronization features were withdrawn and marked "Result not reportable" (CLM-025, CLM-026) due to strong duration confounds ($r=-0.60$ on modern fakes, $r=-0.78$ on reals). SyncNet is excluded from scoring.
5. **Newer Generative Models:** The benchmark was evaluated on FakeAVCeleb (Wav2Lip, faceswap) and early talking-head generators (Hallo, Hallo2, LivePortrait, AniPortrait, EmoPortrait). Newer generative architectures (diffusion video avatars, zero-shot voice cloning, commercial synthesis APIs) were not tested.

---

## 6. Known Defects Log

The following defects were documented during fresh-clone installation testing (`results/final/fresh_clone.md`) and remain catalogued for future maintenance:

1. **DEFECT-CLONE-001: Missing graceful test skip when data files are excluded**
   - *Description:* In `tests/test_vocabulary.py:90`, missing data files produce a hard `AssertionError` instead of a graceful skip (`self.skipTest()`).
   - *Status:* **Open** (No code changes permitted in RC v1.0-final).
2. **DEFECT-CLONE-002: Hardcoded absolute paths in `transcoded_manifest.csv` leak across directory boundaries**
   - *Description:* `data/transcoded/transcoded_manifest.csv` records absolute directory paths (`C:\deepfake-detector\...`). In sibling clone directories on the same host, tests resolve files from the primary checkout.
   - *Status:* **Open**.
3. **DEFECT-CLONE-003: Whisper weights require pre-existing user cache on blank machines**
   - *Description:* `setup.bat` installs the MediaPipe asset per instruction. If run on a blank host without `~/.cache/whisper/base.pt`, `check.py` fails until Whisper base weights are cached.
   - *Status:* **Open**.
