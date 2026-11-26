# VeriSight AI – Phase 4B: Dataset and Leakage Audit

## 1. Absolute Production Preservation Verification

Before commencing Phase 4B multimodal fusion experiments, all existing production checkpoints,
prediction logic, and face tracker components were audited and hashed to ensure zero unintended modification.

| Protected Production File | File Size (Bytes) | Last Modified Timestamp | SHA-256 Checksum | Preservation Status |
| :--- | :---: | :---: | :---: | :---: |
| `audio_classifier.joblib` | 620,649 | 2026-09-04 10:04:48 | `f47e546185997820...` | **LOCKED & PRESERVED** |
| `video_classifier.joblib` | 629,289 | 2026-08-12 19:58:36 | `488becd4f6744271...` | **LOCKED & PRESERVED** |
| `video_av_classifier.joblib` | 900,329 | 2026-09-04 10:04:58 | `b5ab732a84b435cc...` | **LOCKED & PRESERVED** |
| `text_classifier.joblib` | 1,079,049 | 2026-09-04 10:05:08 | `1522da122287fdda...` | **LOCKED & PRESERVED** |
| `final_model.joblib` | 488,601 | 2026-10-14 00:13:36 | `5fcdaeaedf1290da...` | **LOCKED & PRESERVED** |
| `final_model_meta.json` | 3,058 | 2026-10-14 00:13:36 | `2ed029523cf3b6a6...` | **LOCKED & PRESERVED** |
| `face_tracker.py` | 20,466 | 2026-11-18 21:21:05 | `2b9f6d4823f3ba7d...` | **LOCKED & PRESERVED** |
| `predict.py` | 15,265 | 2026-11-18 21:21:46 | `e4a699c8068ca8e5...` | **LOCKED & PRESERVED** |

> [!IMPORTANT]
> **Strict Isolation Protocol:**
> All Phase 4B experimental fusion scripts, base model out-of-fold caches, stacking meta-classifiers,
> evaluation tables, and final test results are strictly confined within `experiments/phase4b_fusion/`.
> No production model weights or runtime inference files will be overwritten or altered.

---

## 2. Dataset and Leakage Audit

### A. Development Cohort Specifications
- **Dataset File:** `data/transcoded/fusion_features_transcoded.csv` merged with `expanded_features_transcoded.csv`.
- **Total Sample Size:** 170 video clips.
- **Class Distribution:** 85 Authentic (50.0%), 85 Manipulated (50.0%) — perfectly balanced.
- **Unique Speaker / Video Clusters:** 159 clusters.
- **Manipulation Subcategories:**
  - Authentic clips: 60 standard CelebV-HQ + 25 high-resolution TalkingHead clips (N=85)
  - Audio swap / Fake audio: 40 clips (N=40)
  - Video facial manipulation / Wav2Lip: 20 clips (N=20)
  - State-of-the-art AI Avatars (TalkingHeadBench: Hallo, Hallo2, LivePortrait, AniPortrait, EmoPortrait): 25 clips (N=25)

### B. Sealed Independent Test Cohort Specifications
- **Manifest File:** `experiments/phase4a2_validation/speaker_disjoint_manifest.csv`.
- **Total Sample Size:** 300 video clips.
- **Class Distribution:** 150 Authentic (150 clips), 150 Wav2Lip Manipulated (150 clips).
- **Unique Celebrity Speakers:** 300 disjoint identities.

### C. Zero-Leakage Verification
- **Speaker Overlap (Dev vs. Test):** **0 shared identities (0.0%)**.
- **Clip ID Overlap (Dev vs. Test):** **0 shared video files (0.0%)**.
- **Source Video Overlap:** **0 shared original YouTube / CelebA source recordings**.

> [!NOTE]
> **Hold-Out Integrity Confirmed:**
> The 300-clip Phase 4A.2 cohort is strictly sealed. It will NOT be accessed during base model training,
> feature selection, meta-classifier training, hyperparameter tuning, or architecture selection.
> It will be evaluated exactly once after the chosen multimodal model is permanently frozen.

---

## 3. Audited Modalities Breakdown

| Modality | Features Extracted | Primary Signal | Known Vulnerability / Limitation | Checkpoint Source |
| :--- | :---: | :--- | :--- | :--- |
| **Visual Branch (Config C)** | 29 | MAR articulation, landmark jitter, temporal flow, skin texture | Slower feature extraction (Farneback flow); sensitive to quiet pauses | `experiments/phase4a2_validation/frozen_config_c_model.joblib` |
| **Audio Branch** | 32 | MFCCs, spectral centroid, zero-crossing rate, RMS energy | **Fails completely on Wav2Lip deepfakes** (23.3% recall) because speech audio is authentic | `models/audio_classifier.joblib` |
| **Text Branch** | 8 | Word count, unique word ratio, word length, char entropy | **Pure noise for deepfakes** (AUC 0.4684); missing when speech is brief or absent | `models/text_classifier.joblib` |
| **SyncNet AV Sync** | 2 | Audio-visual offset and confidence | Unreliable live extraction; AUC 0.5052 (random chance) on dev set | `src/phase8/task5_syncnet` |
