# Clean Clone Installation & Verification Report

## 1. Environment & Setup Metadata
- **Project Root**: `C:\deepfake-detector`
- **Sibling Clone Directory**: `C:\deepfake-detector-clean`
- **Clone Commit Hash**: `c2c6164bda605f0e65691fdc938408a9fd372265`
- **Setup Script**: `setup.bat` executed unattended from clone root
- **Setup Execution Time**: **277.02 seconds** (4 minutes 37.02 seconds)
  - Created isolated virtual environment (`venv`) with Python 3.11.9
  - Installed all 123 pinned packages from `requirements.txt`
  - Validated MediaPipe task model manifest (`models/weights_manifest.json`)
  - Executed integrity check (`check.py`) with zero errors

---

## 2. Integrity Verification (`check.py`) Output in Clean Clone
```text
========================================================================
Multimodal Deepfake Detector - System & Environment Integrity Check
========================================================================
1. Project Root:         C:\deepfake-detector-clean
2. Python Version:        3.11.9 (C:\deepfake-detector-clean\venv\Scripts\python.exe)
3. Model Hash:           5fcdaeaedf1290dab7da7f93e9db0735cbd36f133cd9a4e370bfb0831aa6960c
   Expected Hash:        5fcdaeaedf1290dab7da7f93e9db0735cbd36f133cd9a4e370bfb0831aa6960c
4. Feature Count:        50 (names list: 50)
5. Decision Threshold:   0.50
6. FFmpeg Binary:        C:\deepfake-detector-clean\venv\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe (OK)
7. MediaPipe Model:      C:\deepfake-detector-clean\models\face_landmarker.task (3,758,596 bytes, OK)
8. Whisper Base Model:   C:\Users\Admin\.cache\whisper\base.pt (145,262,807 bytes, OK)
========================================================================
INTEGRITY CHECK PASSED: All environment, model, and system checks OK.
========================================================================
```

---

## 3. Full Test Suite Execution in Clean Clone
Executed:
`venv\Scripts\python -m unittest tests.test_parity tests.test_smoke tests.test_grouping tests.test_vocabulary tests.test_golden tests.test_offline tests.test_api tests.test_reliability`

- **Total Tests Run**: 27
- **Passed**: 26
- **Failed**: 1 (`tests.test_vocabulary.TestVocabulary.test_predict_response_vocabulary`)
- **Errors**: 0
- **Skips**: 0
- **Total Execution Time**: 165.37 seconds

### Suite Breakdown
| Test Module | Tests Run | Passed | Failed | Skipped | Notes |
|:---|:---:|:---:|:---:|:---:|:---|
| `tests.test_parity` | 5 | 5 | 0 | 0 | Resolved media via absolute paths in manifest |
| `tests.test_smoke` | 11 | 11 | 0 | 0 | Resolved media via absolute paths in manifest |
| `tests.test_grouping` | 1 | 1 | 0 | 0 | Standalone logic on tracked CSV |
| `tests.test_vocabulary` | 5 | 4 | 1 | 0 | FAILED: `test_predict_response_vocabulary` |
| `tests.test_golden` | 1 | 1 | 0 | 0 | Resolved media via absolute paths in manifest |
| `tests.test_offline` | 1 | 1 | 0 | 0 | Resolved media via absolute paths in manifest |
| `tests.test_api` | 1 | 1 | 0 | 0 | Resolved media via absolute paths in manifest |
| `tests.test_reliability` | 2 | 2 | 0 | 0 | Resolved media via absolute paths in manifest |

---

## 4. Skip Analysis & Data-Exclusion Behavior
- **Observed Skips**: **0 tests skipped**.
- **Explanation**: The test suite does not implement `unittest.skipTest()` or `@unittest.skipIf(...)` conditionals for missing video files.
- **Observed Failure Trace**:
  ```text
  ======================================================================
  FAIL: test_predict_response_vocabulary (tests.test_vocabulary.TestVocabulary.test_predict_response_vocabulary)
  Verify predict structured response contains no forbidden whole words.
  ----------------------------------------------------------------------
  Traceback (most recent call last):
    File "C:\deepfake-detector-clean\tests\test_vocabulary.py", line 90, in test_predict_response_vocabulary
      self.assertTrue(os.path.exists(sample_video), f"Sample clip missing: {sample_video}")
  AssertionError: False is not true : Sample clip missing: data/transcoded/FakeAVCeleb/real/RVrRA_Caucasian_(American)_men_id04073_00021.mp4
  ```

---

## 5. Reliability Path Exercise in Clean Clone
Exercised the reliability gating path on an independent synthetic clip created with FFmpeg inside the clone without relying on external media:
- **Generation Command**:
  ```bash
  ffmpeg -y -f lavfi -i color=c=blue:s=256x256:r=25:d=5 \
         -f lavfi -i anullsrc=channel_layout=mono:sample_rate=16000 \
         -c:v libx264 -c:a aac -t 5 -shortest silent_exercise.mp4
  ```
- **Inference Results**:
  - `verdict`: `"cannot_assess"`
  - `reliability.is_reliable`: `False`
  - `reasons`:
    1. `"no speech detected in audio"`
    2. `"face tracking is below 50% of analysed frames"`
    3. `"speech is under 3 seconds"`
    4. `"transcript is empty"`

---

## 6. Defect Log (Manual Steps & Portability Issues)
Per Prompt instruction: *"Record every manual step you needed that is not in setup.bat. Each one is a defect. Fix nothing in the clone and change nothing in the main folder."*

1. **DEFECT-CLONE-001: Missing graceful test skip when data files are excluded**
   - *Impact*: In `tests/test_vocabulary.py:90`, missing data files produce a hard `AssertionError` rather than a graceful skip (`self.skipTest()`).
2. **DEFECT-CLONE-002: Hardcoded absolute paths in `transcoded_manifest.csv` leak across directory boundaries**
   - *Impact*: `data/transcoded/transcoded_manifest.csv` records absolute paths (`C:\deepfake-detector\...`). In a sibling clone on the same machine, tests unintentionally resolve files from the primary repository rather than checking local clone paths. On an isolated machine without `C:\deepfake-detector`, all 24 data-dependent tests would fail with `AssertionError`.
3. **DEFECT-CLONE-003: Whisper weights require pre-existing user cache on blank machines**
   - *Impact*: `setup.bat` only downloads the MediaPipe model asset (complying with the instruction *"Nothing else is downloaded during setup"*). If run on a blank machine where `~/.cache/whisper/base.pt` does not exist, `check.py` fails until a user manually runs `python -c "import whisper; whisper.load_model('base')"`.
