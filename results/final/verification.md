# Verification Report: Final Quality Gate Audit

**Execution Date:** 2026-11-15  
**Working Directory:** `C:\deepfake-detector`  
**Purpose:** Pre-release verification audit of environment, test suite, reproduction script, vocabulary compliance, batch triage execution, and report number audit.

---

## 1. Step-by-Step Command Execution and Output Summaries

### Step 1: Git Tag & Working Tree Integrity
- **Commands Executed:**
  ```cmd
  git rev-parse v1.0-final
  git rev-parse HEAD
  git status
  ```
- **Output Summary:**
  - `v1.0-final` commit: `64d7ec52bc3f7bb644d715abc85c7e216bc2f019`
  - Current `HEAD` commit: `a0b80bc9832f5a9cde0acd7b8c1370bdd0d1528b`
  - Status: Working tree is clean (`nothing to commit, working tree clean`).
  - *Audit Finding:* `v1.0-final` points to HEAD~1 (`64d7ec5` where RELEASE.md was committed), while HEAD is commit `a0b80bc` (`Figures from saved outputs`). **Status: FAIL (tag differs from current HEAD).**

---

### Step 2: Environment Integrity, Reproduction, and Test Suite
- **Commands Executed:**
  ```cmd
  venv\Scripts\python check.py
  venv\Scripts\python reproduce_results.py
  venv\Scripts\python -m unittest discover tests -v
  ```
- **Output Summary:**
  1. `check.py`: **Passed (8/8 checks)**. Validated Python 3.11.9, frozen model SHA-256 (`5fcdaeaedf1290dab7da7f93e9db0735cbd36f133cd9a4e370bfb0831aa6960c`), 50 features, threshold 0.50, bundled FFmpeg, MediaPipe float16 asset, and Whisper base weights.
  2. `reproduce_results.py`: **Passed**. Recomputed metrics for all available scripts. Summary counts: **Match: 13, Mismatch: 0, Not reproducible: 16**. Zero mismatches on any `Present` claim.
  3. `unittest discover tests -v`: **Passed**. Executed **27 tests in 152.42s**. 27 passed, 0 failed, 0 errors, 0 skipped.
- **Audit Finding:** **Status: PASS.**

---

### Step 3: Number Audit Against `report/report.md`
- **Commands Executed:**
  ```cmd
  # Built results/final/numbers_allowed.csv
  # Audited presence of report/report.md
  ```
- **Output Summary:**
  - Built `results/final/numbers_allowed.csv` (40 rows from Present/Present with qualifier ledger claims and threshold metrics rows). SHA-256: `c91f717245a4e946fc93fd596b2ba4791c451413805d0438e54c5d91ba9aedfb`.
  - Target draft `report/report.md` does not exist on disk.
  - Recorded `NOT FOUND` status in `results/final/number_audit.csv`.
- **Audit Finding:** `report/report.md` is absent. **Status: FAIL (Target file missing).**

---

### Step 4: Final Vocabulary Enforcement Audit
- **Command Executed:**
  ```cmd
  venv\Scripts\python -m unittest tests.test_vocabulary -v
  ```
- **Output Summary:**
  - Ran 5 vocabulary tests in 31.96s across `src/api/app.py`, `src/api/main.py`, health check response, predict structured response, and `cannot_assess` response reasons.
  - **5 passed, 0 failed**. Zero occurrences of forbidden whole words (`fake`, `real`, `genuine`, `authentic`, `deepfake`, `verified`, `evidence`, `accurate`, `reliable`, `generalises`, `detects`, `production-ready`).
- **Audit Finding:** **Status: PASS.**

---

### Step 5: Batch Processing on Five Corpus Clips
- **Command Executed:**
  ```cmd
  venv\Scripts\python -m src.pipeline.batch test_batch_corpus --batch-id verify_batch_005
  ```
- **Output Summary:**
  - Processed 5 representative corpus clips (FakeAVCeleb real, audio-fake, video-fake, CelebV-HQ real, and TalkingHeadBench modern fake).
  - Output written to `results/batches/verify_batch_005/queue.csv`.
  - Row count: Exactly 5 rows (one per input file).
  - Labels present: `Flagged for review` (3 rows), `Not flagged` (2 rows). All values belong to the approved three-label set (`Flagged for review`, `Not flagged`, `Cannot assess`).
- **Audit Finding:** **Status: PASS.**

---

## 2. SHA-256 Input Files Manifest

| File Path | SHA-256 Hex Digest |
|---|---|
| `models/final_model.joblib` | `5fcdaeaedf1290dab7da7f93e9db0735cbd36f133cd9a4e370bfb0831aa6960c` |
| `models/final_model_meta.json` | `2ed029523cf3b6a671839213f261bf1977d0e291f1bc39f1fc3fa6160bab2c8d` |
| `models/face_landmarker.task` | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| `models/weights_manifest.json` | `b2cc252daa1daefde3ccd071472822bd4bc4449dd1f70c866c0b56145ad0b822` |
| `results/phase8/claims_ledger.csv` | `870e433cd1e24a0bc958ade4c0504e4bb9e5a6b21aa7d007be59a4fb01cbcf1c` |
| `results/final/threshold_metrics.csv` | `f630766cb63f726c72e0d32e41dbb4fe5db84a9d6c5170fe5b6ac8be4fd066c0` |
| `data/transcoded/fusion_features_transcoded.csv` | `9a3bb37b026c601f08cbac491b798966211e0d8e87ea083f51592079a4fc7180` |
| `data/transcoded/transcoded_manifest.csv` | `3396a98037cb20c6e4048176832a4b36f2bc1abb7d227d62706bf4f6dc0f3a29` |
| `results/final/numbers_allowed.csv` | `c91f717245a4e946fc93fd596b2ba4791c451413805d0438e54c5d91ba9aedfb` |
| `src/api/app.py` | `b89299373c95899d346c3f6f2395baa275a42d3e5cf9c3b058e6ffdd60e8ce9a` |
| `src/api/main.py` | `799b9ceb476c38ea135a885c1b338ef0e5783b375a51ecdd9fcf2aee29f19e51` |
| `src/pipeline/predict.py` | `aa93661925b7b209d78d113411c919ee49973ca88081ba443eec773d8e7b75dd` |
| `src/pipeline/batch.py` | `7ae3cc590ea26427dc66701b549818e600461b4f80b5a7aeddf79768ca2a57d0` |
