# VeriSight-AI-Multimodal-Deepfake-Detector-
A triage aid designed to assist human analysts in prioritizing short audiovisual recordings of speaking individuals for secondary review.

---

## 1. Overview and Purpose

This tool serves strictly as a triage mechanism. It scores audiovisual media across 48 acoustic, kinematic, and linguistic features using a frozen Random Forest model. 

The software does not establish ground truth. Its output reflects statistical anomalies in the analyzed modalities and indicates whether a recording warrants manual inspection based on a fixed decision threshold of 0.50.

### Standing Operational Disclaimer
> *"This shows what the model used, not what is true about this video. Not checked: audio-visual sync, generator identity, image-only edits, footage without a visible speaking face."*

---

## 2. Installation and Quickstart

### Automated Setup
From the project root on a 64-bit Windows machine:
```cmd
setup.bat
```
This script provisions an isolated virtual environment (`venv`), installs pinned dependencies from `requirements.txt`, fetches the MediaPipe facial landmark model asset, and runs system validation via `check.py`.

### Starting the Service
Launch the local web interface and API service:
```cmd
start.bat
```
The interactive application opens at `http://localhost:8000`.

### Batch Processing
To process a directory of MP4 files into a prioritized review queue:
```cmd
run_batch.bat <folder_path>
```
Outputs a ranked queue table (`queue.csv` and `queue.html`) within `results/batches/<batch_id>/`.

---

## 3. Output Categories

Every assessed video receives exactly one status:

- `flagged`: The score meets or exceeds the 0.50 threshold. The item is queued for human inspection.
- `not_flagged`: The score is below the 0.50 threshold.
- `cannot_assess`: Operational conditions are insufficient for evaluation. Common causes include absence of an audio track, lack of spoken audio, speech shorter than 3.0 seconds, face tracking on fewer than 50% of analyzed frames, or an empty transcript.

---

## 4. Reproducing Claims Ledger Numbers

Headline metrics and claims ledger values can be reproduced across fixed cross-validation seeds (seeds 42 to 61) using:
```cmd
venv\Scripts\python reproduce_results.py
```
This utility recalculates metrics from cached inputs, compares them against `results/phase8/claims_ledger.csv`, and writes comparison results to `results/final/reproduced_numbers.csv`.

---

## 5. Measured Bounds and Further Information

For empirical operating characteristics, false-positive estimates, compression stability evaluations, untested conditions, and the known defect log, see [RELEASE.md](RELEASE.md).

---

## 6. Licences

- **Code:** Apache License 2.0. See individual headers and package documentation.
- **Model Components:**
  - Whisper base model: MIT License (OpenAI).
  - MediaPipe Face Landmarker: Apache License 2.0 (Google LLC).
  - scikit-learn Random Forest: BSD 3-Clause License.
- **Datasets:** Evaluation datasets (FakeAVCeleb, CelebV-HQ, TalkingHeadBench) remain subject to their respective upstream research and non-commercial licensing terms.
