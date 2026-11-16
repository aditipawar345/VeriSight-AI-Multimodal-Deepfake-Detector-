# Reconciled Project Summary: Multimodal Media Assessment Tool (v1.0-final)

---

## 1. Executive & Release Overview

- **Release Tag:** `v1.0-final`
- **Commit Hash:** `ceb593ccc0428a028637d01932a236d294e065d6`
- **Working Tree:** Clean (`master` branch)
- **Frozen Model:** [`models/final_model.joblib`](file:///C:/deepfake-detector/models/final_model.joblib)  
  - SHA-256: `5fcdaeaedf1290dab7da7f93e9db0735cbd36f133cd9a4e370bfb0831aa6960c`
  - Architecture: Scikit-learn `RandomForestClassifier` (200 estimators, `class_weight='balanced'`)
- **Operating Threshold:** Frozen strictly at **`0.50`** (no post-hoc tuning or threshold searches)
- **Primary Tool Purpose:** A triage and prioritization aid for human reviewers assessing short video recordings of speaking individuals. It does not establish ground truth; it highlights recordings exhibiting statistical feature similarity to known manipulation patterns.

---

## 2. System Architecture & Operational Pipeline

```mermaid
flowchart TD
    In["Input Video (.mp4)"] --> Val["Validation & Integrity Check\n(Readability, SHA-256)"]
    Val --> Norm["Standardization (normalize_video)\n256x256 @ 25 fps CFR, H.264\n16 kHz Mono Audio, EBU R128 Loudnorm"]
    
    Norm --> Aud["Audio Channel\n(32 Acoustic Features: MFCCs, Spectral, RMS)"]
    Norm --> Vid["Video Kinematics\n(8 Mouth Aspect Ratio & Lip Landmarks)"]
    Norm --> Txt["Whisper NLP Channel\n(8 Text Metrics from Transcript)"]
    
    Aud & Vid & Txt --> Rel{"Operational Checks"}
    
    Rel -- "Face tracked < 50% OR\nSpeech < 3.0s OR\nNo audio track OR\nTranscript empty" --> CA["Verdict: 'cannot_assess'\n(Explicit Reason Recorded)"]
    
    Rel -- "Checks Pass" --> Clf["Frozen Random Forest Model\n(48 Features)"]
    Clf --> Score["Model Score p_fake\n(Range: 0.0 to 1.0)"]
    
    Score --> Dec{"Threshold 0.50"}
    Dec -- "Score >= 0.50" --> Flg["Verdict: 'flagged'\n(Queued for Human Review)"]
    Dec -- "Score < 0.50" --> NFlg["Verdict: 'not_flagged'"]
```

### Operational Labels & Score Interpretation
Every evaluated clip receives exactly one verdict:
1. `flagged`: Model score $\ge 0.50$. The clip exhibits statistical similarity to the multimodal feature distributions of the training fakes and is routed to a human reviewer for priority inspection.
2. `not_flagged`: Model score $< 0.50$. The clip exhibits closer statistical similarity to authentic training footage.
3. `cannot_assess`: Operational requirements were not met (e.g., no audio track, no speech detected, speech duration under 3.0 seconds, face tracking on fewer than 50% of analyzed frames, or empty transcript).

### Operational Performance at 5% Base Rate (In Plain Words)
In operational environments, deepfakes are typically rare relative to authentic media. At a realistic baseline prevalence where 5% of incoming clips are manipulated:
- **Positive Predictive Value (PPV):** **14.61%** (CLM-009, deterministic Bayes with sensitivity $s=0.4588$ and false-positive rate $f=0.1412$).
- **Plain-Language Meaning:** Out of every 100 clips flagged by the tool for review, approximately 15 will be actual manipulations, while approximately 85 will be authentic recordings flagged in error (false alarms).
- **Score Meaning:** The tool's output score represents statistical similarity to the features of the training fakes, rather than an objective probability that a specific real-world recording is fraudulent.

### Standing Mandatory Disclaimer
Rendered across the interactive UI, API responses, batch exports, and documentation:
> *"This shows what the model used, not what is true about this video. Not checked: audio-visual sync, generator identity, image-only edits, footage without a visible speaking face."*

---

## 3. Verified Claims Ledger Results (Present Rows)

Headline discrimination and triage figures are reproduced by [`reproduce_results.py`](file:///C:/deepfake-detector/reproduce_results.py) and certified against [`results/phase8/claims_ledger.csv`](file:///C:/deepfake-detector/results/phase8/claims_ledger.csv) ($n=170$ clips, 146 disjoint speaker union clusters).

### A. Discrimination & Cross-Validation Metrics
| Claim ID | Metric Description | Value | 95% Confidence Interval / Bounds | Sample Size ($n$) | Ledger Status | Reproduction Status |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **CLM-001** | Union-Grouped 5-Fold AUC (Seed 42) | **0.7548** | [0.6779, 0.8276] (Cluster Bootstrap) | 170 | Present | Match |
| **CLM-002** | Repeated Union-Grouped AUC Mean $\pm$ SD | **0.7486** | Range [0.6827, 0.7799], $\text{SD}=0.0228$ | 170 (20 seeds) | Present | Match |
| **CLM-010** | Second-Encode Sensitivity Paired Mean Diff | **+0.0087** | [-0.0032, +0.0202] (Bootstrap), $\text{SD}=0.0325$ | 30 | Present | Match |
| **CLM-011** | Real-vs-Real Provenance Balanced Accuracy | **65.00%** | Chance Baseline: 50.00% | 85 | Present | Match |
| **CLM-012** | Nested Feature Selection Accuracy Loss | **-1.11 pp** | $\text{SD}=8.09\text{ pp}$ vs 70.00% baseline | 170 | Present | Match |
| **CLM-013** | Speaker Identity Leakage Effect ($\Delta \text{AUC}$) | **+0.0120** | [+0.0025, +0.0233], $\text{SD}=0.0238$ | 170 | Present | Match |

### B. Out-of-Fold Operating Characteristics at Threshold 0.50
Evaluated on unseen speakers across 20 random cross-validation seeds (42 to 61) from [`results/final/threshold_metrics.csv`](file:///C:/deepfake-detector/results/final/threshold_metrics.csv) and [`results/final/threshold_metrics_summary.md`](file:///C:/deepfake-detector/results/final/threshold_metrics_summary.md):

| Metric | Median across 20 Seeds | Range across 20 Seeds | Seed 42 Point Value | Seed 42 95% Cluster-Bootstrap CI | Sample Size ($n$) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Recall on Fakes (TPR)** | **67.06%** | [57.65%, 70.59%] | **70.59%** (60/85) | [60.53%, 80.44%] | 170 (85 fakes) |
| **False-Positive Rate on Reals (FPR)** | **30.00%** | [24.71%, 35.29% | **30.59%** (26/85) | [20.93%, 40.79%] | 170 (85 reals) |
| **Balanced Accuracy** | **68.24%** | [62.35%, 71.76%] | **70.00%** (119/170) | [63.08%, 76.61%] | 170 |

> [!NOTE]
> **Reconciliation of Seed-42 vs. Median Balanced Accuracy:**  
> The Seed-42 balanced accuracy is **70.00%**, which differs from the cross-split median of **68.24%**. Seed 42 represents one specific partition realization where the model achieved TPR = 70.59% (60/85) and TNR = 69.41% (59/85), yielding $(70.5882\% + 69.4118\%)/2 = 70.00\%$. Across all 20 random grouping splits (seeds 42 to 61), TPR varies between 57.65% and 70.59%, while FPR varies between 24.71% and 35.29%, producing a 20-seed median balanced accuracy of 68.24%.

### C. Triage Review Queue Performance (Top 30% Review Budget)
Sourced from [`results/phase8/claims_ledger.csv`](file:///C:/deepfake-detector/results/phase8/claims_ledger.csv) and [`results/phase8/cv_20seeds_grouped.csv`](file:///C:/deepfake-detector/results/phase8/cv_20seeds_grouped.csv):

| Claim ID | Metric Description | Seed 42 Point Value (Counts) | Seed 42 95% Wilson CI | Median across 20 Splits | Range across 20 Splits | Sample Size ($n$) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **CLM-004** | Overall Triage Recall (Top 30% Budget) | **45.88%** (39/85) | [35.70%, 56.42%] | **45.88%** | [40.00%, 49.41%] | 170 (85 fakes) |
| **CLM-005** | Reviewed Queue Precision | **76.47%** (39/51) | [63.24%, 86.00%] | — | — | 51 reviewed |
| **CLM-006** | Voice-Clone (Audio-Fake) Recall | **72.50%** (29/40) | [57.16%, 83.89%] | **75.00%** | [65.00%, 82.50%] | 40 audio-fakes |
| **CLM-007** | Face-Swap (Video-Fake) Recall | **10.00%** (2/20) | [2.79%, 30.10%] | **15.00%** | [5.00%, 25.00%] | 20 video-fakes |
| **CLM-008** | Modern-Fake Recall (Seen Generators) | **32.00%** (8/25) | [17.20%, 51.59%] | **28.00%** | [20.00%, 40.00%] | 25 modern-fakes |
| **CLM-009** | Triage PPV at 5% Base Rate | **14.61%** | Deterministic Bayes ($s=0.4588, f=0.1412$) | — | — | 170 |

> [!IMPORTANT]
> **Reconciliation of Counts vs. Split Medians:**  
> - The fractions **29/40 (72.50%)**, **2/20 (10.00%)**, and **8/25 (32.00%)** are the **exact Seed-42 realizations** recorded in `claims_ledger.csv` rows 7, 8, and 9. Together, they sum to $29 + 2 + 8 = 39$ total fakes caught out of $40 + 20 + 25 = 85$ fakes ($39/85 = 45.88\%$), which constitutes the 39 fakes in the top 51 reviewed clips for Seed 42 ($39/51 = 76.47\%$).
> - In contrast, the figures **75.0%**, **15.0%**, and **28.0%** shown in [`results/final/figures/triage_by_type.png`](file:///C:/deepfake-detector/results/final/figures/triage_by_type.png) represent the **medians across all 20 cross-validation splits** (seeds 42 to 61) from `results/phase8/cv_20seeds_grouped.csv`.  
> - For Face-Swap manipulations (CLM-007), both the Seed-42 capture rate (10.00%) and the 20-split median (15.00%) remain substantially below the 30% random review baseline, demonstrating that visual mouth-artifact detectors do not prioritize face-swap media.

---

## 4. Hardware Runtime & In-Sample Compression Stability

### Runtime Benchmark ([`results/final/timing.csv`](file:///C:/deepfake-detector/results/final/timing.csv))
Evaluated on recovered original source files across the first 10 sampled clips (model loading excluded; 1 warm-up clip discarded):
- **Hardware Profile:** 12th Gen Intel(R) Core(TM) i3-1215U (6 cores / 8 logical processors), 7.69 GB visible RAM
- **Median Analysis Time:** **8.13 s**
- **Maximum Analysis Time:** **12.76 s**
- **Minimum Analysis Time:** **4.50 s**
- **Mean Analysis Time:** **8.13 s**

### Compression Stability Benchmark ([`results/final/stability.csv`](file:///C:/deepfake-detector/results/final/stability.csv))
Evaluated across 60 sampled original clips (20 real, 20 audio-fake, 20 video-fake) over 240 continuous scoring passes through the frozen pipeline:
*(Table reflects in-sample score stability only, not detection accuracy. Spatial downscaling was not tested.)*

| Variant | Encoding Parameters | Flips ($k/n$) | Flip Rate (at 0.50) | 95% Bootstrap CI | Median $\|\Delta p\|$ | Median $\|\Delta p\|$ 95% Bootstrap CI |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **`video_crf28`** | Video CRF 28, Audio unchanged | 0 / 60 | **0.00%** | [0.00%, 0.00%] | **0.0095** | [0.0063, 0.0123] |
| **`video_crf35`** | Video CRF 35, Audio unchanged | 1 / 60 | **1.67%** | [0.00%, 5.00%] | **0.0202** | [0.0127, 0.0249] |
| **`audio_24k`** | 16 kHz Mono AAC 24 kbps, Video unchanged | 3 / 60 | **5.00%** | [0.00%, 11.67%] | **0.0358** | [0.0245, 0.0485] |

---

## 5. Explicitly Untested Conditions & Methodological Limits

1. **Text Channel Contribution:** Pre-registered sensitivity analysis ([`results/final/text_sensitivity.csv`](file:///C:/deepfake-detector/results/final/text_sensitivity.csv)) showed a paired difference in AUC of $+0.0014 \pm 0.0133$ with a 95% cluster-bootstrap CI of $[-0.0120, +0.0144]$ spanning zero (**"no detectable contribution"**). The channel is retained solely for schema backward-compatibility.
2. **Resolution Loss & Scaling:** No spatial downscaling (e.g., 480p, 360p), frame-rate decimation, interlacing, or social platform re-encoding pipelines (e.g., WhatsApp, Twitter, TikTok) were tested.
3. **Demographic Group Parity:** Disaggregated error rates across gender, age brackets, geographic origin, and ethnic categories have not been audited for demographic parity.
4. **SyncNet Audio-Visual Synchrony:** Withdrawn from claims and scoring (CLM-025, CLM-026 marked "Result not reportable") due to severe duration confounding ($r=-0.60$ on modern fakes, $r=-0.78$ on reals).
5. **Modern Zero-Shot Generators:** When evaluated on modern talking-head generators absent from training (CLM-015, CLM-016), the model achieved zero-shot AUCs of **0.4824** and **0.4558** (both CIs span chance 0.50). **Zero-shot ranking ability on unseen generators is not demonstrated.**

---

## 6. Generated Figures Inventory ([`results/final/figures/`](file:///C:/deepfake-detector/results/final/figures/))

All figures are slide-ready PNGs generated strictly from saved outputs without new computation, with footers documenting source files and SHA-256 hashes:

1. [`auc_seeds.png`](file:///C:/deepfake-detector/results/final/figures/auc_seeds.png): Box plots and strip points comparing union-grouped vs. random 5-fold CV AUC across 20 seeds (42–61). Sourced from `results/phase8/cv_20seeds_grouped.csv`.
2. [`triage_by_type.png`](file:///C:/deepfake-detector/results/final/figures/triage_by_type.png): Medians and ranges of capture rates for voice-clones (75.0%), face-swaps (15.0%), and modern fakes (28.0%) against the 30% random baseline. Sourced from `results/phase8/cv_20seeds_grouped.csv`.
3. [`ppv_base_rate.png`](file:///C:/deepfake-detector/results/final/figures/ppv_base_rate.png): Positive predictive values across 1% (3.18%), 5% (14.61%), and 20% (44.83%) hypothetical prevalence base rates. Sourced from `results/phase8/claims_ledger.csv` (CLM-004, CLM-009).
4. [`modern_zero_shot.png`](file:///C:/deepfake-detector/results/final/figures/modern_zero_shot.png): Zero-shot AUC forest plot with CIs prominently marked *"not demonstrated: no detectable ranking"*. Sourced from `results/phase8/claims_ledger.csv` (CLM-015, CLM-016).
5. [`measurement.png`](file:///C:/deepfake-detector/results/final/figures/measurement.png): Status graphic displaying *"Measurement not run"* due to gated ethics approval prerequisite. Sourced from `results/measurement/summary.md` status.

---

## 7. Open Defect Catalog (from `results/final/fresh_clone.md`)

Documented during fresh-clone clean installation testing:
- **`DEFECT-CLONE-001` (Status: Open):** Missing graceful test skip when data files are excluded. `tests/test_vocabulary.py:90` produces a hard `AssertionError` instead of calling `skipTest()` when run without raw media.
- **`DEFECT-CLONE-002` (Status: Open):** Absolute file paths in `data/transcoded/transcoded_manifest.csv` leak across directory boundaries when cloned to sibling folders on the same machine.
- **`DEFECT-CLONE-003` (Status: Open):** Whisper base model weights require pre-existing user cache on blank machines (`setup.bat` installs MediaPipe only; Whisper `base.pt` is loaded into user cache on first use).

---

## 8. Final Repository Verification Status

- **Integrity Check (`check.py`):** **Passed** (8/8 system and model integrity checks).
- **Test Suite (`unittest discover tests -v`):** **Passed**
  - **Total Tests Run:** **27**
  - **Passed:** **27**
  - **Failures:** **0**
  - **Errors:** **0**
  - **Skips:** **0**
  - **Execution Time:** **177.18 seconds**
- **Vocabulary Compliance (`tests.test_vocabulary`):** **Passed** (0 forbidden whole words in UI templates, API routes, or responses).
- **Batch Processing Test:** **Passed** (Processed 5 corpus clips; 5 rows in `queue.csv`; all verdicts strictly within allowed label vocabulary).
- **Claims Reproduction (`reproduce_results.py`):** **Passed**
  - **Summary Counts:** **Match: 13, Mismatch: 0, Not reproducible: 16**.
  - **Zero mismatches on any `Present` claim.**

### Detailed Catalog of the 16 "Not Reproducible" Rows
All 16 rows from [`results/final/reproduced_numbers.csv`](file:///C:/deepfake-detector/results/final/reproduced_numbers.csv) are non-headline exploratory variants, retired benchmarks, or unreportable claims. **None appears in this summary as a verified positive result:**

| Claim ID | Metric Name | Ledger Value | Reason for "Not Reproducible" Status | Verification Status in Summary |
|:---|:---|:---:|:---|:---|
| **CLM-003** | Nested-Threshold Balanced Accuracy (20 splits) | 0.6703 | Historical inner-fold threshold search retired; threshold frozen at 0.50. | Not claimed as verified |
| **CLM-014** | Monotonic Risk-Coverage (Selective Classification) | Not monotone | Simulation curve finding from Task 3; no standalone reproducible metric script. | Not claimed as verified |
| **CLM-016** | Zero-Shot Modern Fake AUC (5-fold design) | 0.4558 | Exploratory CV variant; reproduce script evaluates primary 12/13 design (CLM-015). | Cited under "Not demonstrated" |
| **CLM-017** | Modern LOGO Exploratory AUC (12/13 design) | 0.6058 | Exploratory leave-one-generator-out variant; generator identity unverified. | Not claimed as verified |
| **CLM-018** | Modern LOGO Pooled Fake Recall (Threshold 0.50) | 0.6667 | Exploratory LOGO fold variant; generator identity unverified. | Not claimed as verified |
| **CLM-019** | Modern LOGO Pooled Fake Recall (Threshold 0.54) | 0.5417 | Exploratory LOGO fold at obsolete threshold 0.54; generator identity unverified. | Not claimed as verified |
| **CLM-020** | Modern LOGO Mean Real FPR across 6 Folds (0.50) | 0.5385 | Exploratory LOGO fold variant; generator identity unverified. | Not claimed as verified |
| **CLM-021** | Modern LOGO Mean Real FPR across 6 Folds (0.54) | 0.3718 | Exploratory LOGO fold at obsolete threshold 0.54; generator identity unverified. | Not claimed as verified |
| **CLM-022** | Single-Threshold 0.54 Headline Accuracy (170 clips) | 0.6824 | Retired benchmark using obsolete 0.54 decision threshold. | Not claimed as verified |
| **CLM-023** | First-Token Grouped Accuracy 0.50 (170 clips) | 0.7294 | Retired grouping heuristic; superseded by canonical union grouping (146 clusters). | Not claimed as verified |
| **CLM-024** | Phase 2 Historical 72.5% CV Baseline | 0.7250 | Historical un-transcoded 120-clip Phase 2 baseline. | Not claimed as verified |
| **CLM-025** | SyncNet Audio-Visual Consistency Features | Result not reportable | Withdrawn due to temporal sequence ambiguity and duration confounds. | Explicitly cited as Withdrawn |
| **CLM-026** | Modern-Set SyncNet AUC (0.9049) | Result not reportable | Withdrawn due to severe duration confounds ($r=-0.60, r=-0.78$). | Explicitly cited as Withdrawn |
| **CLM-027** | OOF Fake Recall at 0.50 (Median across 20 seeds) | 0.6706 | Computed by `compute_threshold_metrics.py`, not legacy reproduction table. | Verified in Table 3.B from CSV |
| **CLM-028** | OOF Real FPR at 0.50 (Median across 20 seeds) | 0.3000 | Computed by `compute_threshold_metrics.py`, not legacy reproduction table. | Verified in Table 3.B from CSV |
| **CLM-029** | OOF Balanced Accuracy at 0.50 (Median across 20 seeds)| 0.6824 | Computed by `compute_threshold_metrics.py`, not legacy reproduction table. | Verified in Table 3.B from CSV |

---

## 9. Comprehensive Reconciliation & Source Traceability Audit Table

Every numeric value presented across this summary traces exactly to verified repository output files, documented below (also saved to [`results/final/summary_reconciliation_audit.csv`](file:///C:/deepfake-detector/results/final/summary_reconciliation_audit.csv)):

| Section | Metric / Number Description | Value in Summary | Source File | Row / Location in Source File | Value in Source File | Match Status |
|:---|:---|:---:|:---|:---|:---:|:---:|
| 1. Overview | RandomForest Estimators | 200 | `models/final_model_meta.json` | classifier default | 200 | Exact Match |
| 1. Overview | Decision Threshold | 0.50 | `models/final_model_meta.json` | `decision_policy.optimal_threshold` | 0.5 | Exact Match |
| 2. Pipeline | Video Target Dimensions | 256x256 | `src/pipeline/standardize.py` | `normalize_video()` | 256x256 | Exact Match |
| 2. Pipeline | Video Target Frame Rate | 25 fps | `src/pipeline/standardize.py` | `normalize_video()` | 25 | Exact Match |
| 2. Pipeline | Audio Target Sample Rate | 16 kHz | `src/pipeline/standardize.py` | `normalize_video()` | 16000 | Exact Match |
| 2. Pipeline | Audio Features Extracted | 32 | `src/features/audio_features.py` | `extract_audio_features()` | 32 | Exact Match |
| 2. Pipeline | Video Features Extracted | 8 | `src/features/video_features.py` | `extract_video_features()` | 8 | Exact Match |
| 2. Pipeline | Text Features Extracted | 8 | `src/features/text_features.py` | `extract_text_features()` | 8 | Exact Match |
| 2. Pipeline | Face Tracking Threshold | 50% | `src/pipeline/run_analysis.py` | `assess_reliability()` | 0.50 | Exact Match |
| 2. Pipeline | Min Speech Length Threshold | 3.0s | `src/pipeline/run_analysis.py` | `assess_reliability()` | 3.0 | Exact Match |
| 2. Pipeline | Baseline Feature Vector Count | 48 | `reproduce_results.py` | line 34 `base_feats` | 48 | Exact Match |
| 2. Pipeline | Score Output Range | 0.0 to 1.0 | `src/pipeline/run_analysis.py` | `predict_proba` interval | [0.0, 1.0] | Exact Match |
| 2. Pipeline | Triage PPV at 5% Base Rate | 14.61% | `results/phase8/claims_ledger.csv` | CLM-009, col `value` | 0.1461 | Exact Match |
| 2. Pipeline | Flagged Queue Fakes per 100 | ~15 | `results/phase8/claims_ledger.csv` | CLM-009 ($14.61\% \times 100$) | 14.61 | Exact Match |
| 2. Pipeline | Flagged Queue Alarms per 100 | ~85 | `results/phase8/claims_ledger.csv` | $100 - 14.61\%$ | 85.39 | Exact Match |
| 3.A Discrimination | Total Corpus Sample Size ($n$) | 170 | `results/phase8/claims_ledger.csv` | CLM-001, col `n` | 170 | Exact Match |
| 3.A Discrimination | Disjoint Speaker Union Clusters | 146 | `results/phase8/claims_ledger.csv` | CLM-001, col `grouping_rule` | 146 | Exact Match |
| 3.A Discrimination | CLM-001 AUC (Seed 42) | 0.7548 | `results/phase8/claims_ledger.csv` | CLM-001, col `value` | 0.7548 | Exact Match |
| 3.A Discrimination | CLM-001 95% Bootstrap CI | [0.6779, 0.8276] | `results/phase8/claims_ledger.csv` | CLM-001, col `ci_95` | [0.6779, 0.8276] | Exact Match |
| 3.A Discrimination | CLM-002 AUC Mean (20 Seeds) | 0.7486 | `results/phase8/claims_ledger.csv` | CLM-002, col `value` | 0.7486 | Exact Match |
| 3.A Discrimination | CLM-002 AUC Range (20 Seeds) | [0.6827, 0.7799] | `results/phase8/claims_ledger.csv` | CLM-002, col `ci_95` | Range [0.6827, 0.7799] | Exact Match |
| 3.A Discrimination | CLM-002 AUC SD (20 Seeds) | 0.0228 | `results/phase8/claims_ledger.csv` | CLM-002, col `ci_95` | SD=0.0228 | Exact Match |
| 3.A Discrimination | CLM-010 Paired Mean Diff | +0.0087 | `results/phase8/claims_ledger.csv` | CLM-010, col `value` | 0.0087 | Exact Match |
| 3.A Discrimination | CLM-010 95% Bootstrap CI | [-0.0032, +0.0202] | `results/phase8/claims_ledger.csv` | CLM-010, col `ci_95` | [-0.0032, +0.0202] | Exact Match |
| 3.A Discrimination | CLM-010 SD | 0.0325 | `results/phase8/claims_ledger.csv` | CLM-010, col `ci_95` | SD=0.0325 | Exact Match |
| 3.A Discrimination | CLM-010 Sample Size | 30 | `results/phase8/claims_ledger.csv` | CLM-010, col `n` | 30 | Exact Match |
| 3.A Discrimination | CLM-011 Balanced Accuracy | 65.00% | `results/phase8/claims_ledger.csv` | CLM-011, col `value` | 0.65 | Exact Match |
| 3.A Discrimination | CLM-011 Chance Baseline | 50.00% | `results/phase8/claims_ledger.csv` | CLM-011, col `ci_95` | 0.5000 | Exact Match |
| 3.A Discrimination | CLM-011 Sample Size | 85 | `results/phase8/claims_ledger.csv` | CLM-011, col `n` | 85 | Exact Match |
| 3.A Discrimination | CLM-012 Accuracy Loss | -1.11 pp | `results/phase8/claims_ledger.csv` | CLM-012, col `value` | -1.11 | Exact Match |
| 3.A Discrimination | CLM-012 SD | 8.09 pp | `results/phase8/claims_ledger.csv` | CLM-012, col `ci_95` | SD=8.09 pp | Exact Match |
| 3.A Discrimination | CLM-012 Baseline Accuracy | 70.00% | `results/phase8/claims_ledger.csv` | CLM-012, col `ci_95` | 70.00% | Exact Match |
| 3.A Discrimination | CLM-013 Delta AUC | +0.0120 | `results/phase8/claims_ledger.csv` | CLM-013, col `value` | 0.012 | Exact Match |
| 3.A Discrimination | CLM-013 95% Bootstrap CI | [+0.0025, +0.0233] | `results/phase8/claims_ledger.csv` | CLM-013, col `ci_95` | [+0.0025, +0.0233] | Exact Match |
| 3.A Discrimination | CLM-013 SD | 0.0238 | `results/phase8/claims_ledger.csv` | CLM-013, col `ci_95` | SD=0.0238 | Exact Match |
| 3.B Threshold 0.50 | Fake Recall Median (20 Seeds) | 67.06% | `results/final/threshold_metrics.csv` | `median(recall_fake)` | 0.670588 | Exact Match |
| 3.B Threshold 0.50 | Fake Recall Range (20 Seeds) | [57.65%, 70.59%] | `results/final/threshold_metrics.csv` | `min/max(recall_fake)` | [0.576471, 0.705882] | Exact Match |
| 3.B Threshold 0.50 | Fake Recall Seed 42 Point Value | 70.59% | `results/final/threshold_metrics.csv` | `seed 42 recall_fake` (60/85) | 0.705882 | Exact Match |
| 3.B Threshold 0.50 | Fake Recall Seed 42 95% CI | [60.53%, 80.44%] | `threshold_metrics_summary.md` | Table 1 row 1 | [60.53%, 80.44%] | Exact Match |
| 3.B Threshold 0.50 | Real FPR Median (20 Seeds) | 30.00% | `results/final/threshold_metrics.csv` | `median(fpr_real)` | 0.300000 | Exact Match |
| 3.B Threshold 0.50 | Real FPR Range (20 Seeds) | [24.71%, 35.29%] | `results/final/threshold_metrics.csv` | `min/max(fpr_real)` | [0.247059, 0.352941] | Exact Match |
| 3.B Threshold 0.50 | Real FPR Seed 42 Point Value | 30.59% | `results/final/threshold_metrics.csv` | `seed 42 fpr_real` (26/85) | 0.305882 | Exact Match |
| 3.B Threshold 0.50 | Real FPR Seed 42 95% CI | [20.93%, 40.79%] | `threshold_metrics_summary.md` | Table 1 row 2 | [20.93%, 40.79%] | Exact Match |
| 3.B Threshold 0.50 | Balanced Acc Median (20 Seeds) | 68.24% | `results/final/threshold_metrics.csv` | `median(balanced_accuracy)` | 0.682353 | Exact Match |
| 3.B Threshold 0.50 | Balanced Acc Range (20 Seeds) | [62.35%, 71.76%] | `results/final/threshold_metrics.csv` | `min/max(balanced_accuracy)` | [0.623529, 0.717647] | Exact Match |
| 3.B Threshold 0.50 | Balanced Acc Seed 42 Value | 70.00% | `results/final/threshold_metrics.csv` | `seed 42 balanced_accuracy` | 0.700000 | Exact Match |
| 3.B Threshold 0.50 | Balanced Acc Seed 42 95% CI | [63.08%, 76.61%] | `threshold_metrics_summary.md` | Table 1 row 3 | [63.08%, 76.61%] | Exact Match |
| 3.C Triage | CLM-004 Median across 20 Splits | 45.88% | `results/phase8/cv_20seeds_grouped.csv` | `median(recall_30)` | 0.458824 | Exact Match |
| 3.C Triage | CLM-004 Seed 42 Point Value | 45.88% | `results/phase8/cv_20seeds_grouped.csv` | `seed 42 recall_30` (39/85) | 0.458824 | Exact Match |
| 3.C Triage | CLM-004 Seed 42 95% Wilson CI | [35.70%, 56.42%] | `results/phase8/claims_ledger.csv` | CLM-004, col `ci_95` | [0.3570, 0.5642] | Exact Match |
| 3.C Triage | CLM-005 Precision (Seed 42) | 76.47% | `results/phase8/claims_ledger.csv` | CLM-005, col `value` (39/51) | 0.7647 | Exact Match |
| 3.C Triage | CLM-005 Seed 42 95% Wilson CI | [63.24%, 86.00%] | `results/phase8/claims_ledger.csv` | CLM-005, col `ci_95` | [0.6324, 0.8600] | Exact Match |
| 3.C Triage | CLM-006 Voice-Clone (Seed 42) | 72.50% | `results/phase8/claims_ledger.csv` | CLM-006, col `value` (29/40) | 0.725 | Exact Match |
| 3.C Triage | CLM-006 Seed 42 95% Wilson CI | [57.16%, 83.89%] | `results/phase8/claims_ledger.csv` | CLM-006, col `ci_95` | [0.5716, 0.8389] | Exact Match |
| 3.C Triage | CLM-006 Median across 20 Splits | 75.00% | `results/phase8/cv_20seeds_grouped.csv` | `median(rec_aud_fake)` | 0.75 | Exact Match |
| 3.C Triage | CLM-006 Range across 20 Splits | [65.00%, 82.50%] | `results/phase8/cv_20seeds_grouped.csv` | `min/max(rec_aud_fake)` | [0.65, 0.825] | Exact Match |
| 3.C Triage | CLM-007 Face-Swap (Seed 42) | 10.00% | `results/phase8/claims_ledger.csv` | CLM-007, col `value` (2/20) | 0.1 | Exact Match |
| 3.C Triage | CLM-007 Seed 42 95% Wilson CI | [2.79%, 30.10%] | `results/phase8/claims_ledger.csv` | CLM-007, col `ci_95` | [0.0279, 0.3010] | Exact Match |
| 3.C Triage | CLM-007 Median across 20 Splits | 15.00% | `results/phase8/cv_20seeds_grouped.csv` | `median(rec_vid_fake)` | 0.15 | Exact Match |
| 3.C Triage | CLM-007 Range across 20 Splits | [5.00%, 25.00%] | `results/phase8/cv_20seeds_grouped.csv` | `min/max(rec_vid_fake)` | [0.05, 0.25] | Exact Match |
| 3.C Triage | CLM-008 Modern-Fake (Seed 42) | 32.00% | `results/phase8/claims_ledger.csv` | CLM-008, col `value` (8/25) | 0.32 | Exact Match |
| 3.C Triage | CLM-008 Seed 42 95% Wilson CI | [17.20%, 51.59%] | `results/phase8/claims_ledger.csv` | CLM-008, col `ci_95` | [0.1720, 0.5159] | Exact Match |
| 3.C Triage | CLM-008 Median across 20 Splits | 28.00% | `results/phase8/cv_20seeds_grouped.csv` | `median(rec_mod_fake)` | 0.28 | Exact Match |
| 3.C Triage | CLM-008 Range across 20 Splits | [20.00%, 40.00%] | `results/phase8/cv_20seeds_grouped.csv` | `min/max(rec_mod_fake)` | [0.20, 0.40] | Exact Match |
| 3.C Triage | CLM-009 PPV at 5% Base Rate | 14.61% | `results/phase8/claims_ledger.csv` | CLM-009, col `value` | 0.1461 | Exact Match |
| 3.C Triage | CLM-009 Sensitivity Parameter | 0.4588 | `results/phase8/claims_ledger.csv` | CLM-009, col `ci_95` | s=0.4588 | Exact Match |
| 3.C Triage | CLM-009 FPR Parameter | 0.1412 | `results/phase8/claims_ledger.csv` | CLM-009, col `ci_95` | f=0.1412 | Exact Match |
| 4. Runtime | Timing Sample Size ($n$) | 10 | `results/final/timing.csv` | `len(df)` | 10 | Exact Match |
| 4. Runtime | Warm-up Discarded | 1 | `results/final/stability_summary.md` | Section 1 | 1 | Exact Match |
| 4. Runtime | Visible RAM | 7.69 GB | `results/final/stability_summary.md` | Section 1 | 7.69 GB | Exact Match |
| 4. Runtime | CPU Cores / Threads | 6 cores / 8 logical processors | `results/final/stability_summary.md` | Section 1 | 6 cores / 8 logical processors | Exact Match |
| 4. Runtime | Median Analysis Time | 8.13 s | `results/final/timing.csv` | `median(analysis_time_s)` | 8.13 s | Exact Match |
| 4. Runtime | Maximum Analysis Time | 12.76 s | `results/final/timing.csv` | `max(analysis_time_s)` | 12.76 s | Exact Match |
| 4. Runtime | Minimum Analysis Time | 4.50 s | `results/final/timing.csv` | `min(analysis_time_s)` | 4.50 s | Exact Match |
| 4. Runtime | Mean Analysis Time | 8.13 s | `results/final/timing.csv` | `mean(analysis_time_s)` | 8.13 s | Exact Match |
| 4. Stability | Sampled Original Clips | 60 | `results/final/stability_summary.md` | Section 3 | 60 | Exact Match |
| 4. Stability | Real Clips Sampled | 20 | `results/final/stability_summary.md` | Section 3 | 20 | Exact Match |
| 4. Stability | Audio-Fake Clips Sampled | 20 | `results/final/stability_summary.md` | Section 3 | 20 | Exact Match |
| 4. Stability | Video-Fake Clips Sampled | 20 | `results/final/stability_summary.md` | Section 3 | 20 | Exact Match |
| 4. Stability | Total Scoring Passes | 240 | `results/final/stability_summary.md` | Section 3 | 240 | Exact Match |
| 4. Stability | `video_crf28` Flips ($k/n$) | 0 / 60 | `results/final/stability_summary.md` | Table 1 row 1 | 0 / 60 | Exact Match |
| 4. Stability | `video_crf28` Flip Rate | 0.00% | `results/final/stability_summary.md` | Table 1 row 1 | 0.00% | Exact Match |
| 4. Stability | `video_crf28` 95% Bootstrap CI | [0.00%, 0.00%] | `results/final/stability_summary.md` | Table 1 row 1 | [0.00%, 0.00%] | Exact Match |
| 4. Stability | `video_crf28` Median $\|\Delta p\|$ | 0.0095 | `results/final/stability_summary.md` | Table 1 row 1 | 0.0095 | Exact Match |
| 4. Stability | `video_crf28` Median CI | [0.0063, 0.0123] | `results/final/stability_summary.md` | Table 1 row 1 | [0.0063, 0.0123] | Exact Match |
| 4. Stability | `video_crf35` Flips ($k/n$) | 1 / 60 | `results/final/stability_summary.md` | Table 1 row 2 | 1 / 60 | Exact Match |
| 4. Stability | `video_crf35` Flip Rate | 1.67% | `results/final/stability_summary.md` | Table 1 row 2 | 1.67% | Exact Match |
| 4. Stability | `video_crf35` 95% Bootstrap CI | [0.00%, 5.00%] | `results/final/stability_summary.md` | Table 1 row 2 | [0.00%, 5.00%] | Exact Match |
| 4. Stability | `video_crf35` Median $\|\Delta p\|$ | 0.0202 | `results/final/stability_summary.md` | Table 1 row 2 | 0.0202 | Exact Match |
| 4. Stability | `video_crf35` Median CI | [0.0127, 0.0249] | `results/final/stability_summary.md` | Table 1 row 2 | [0.0127, 0.0249] | Exact Match |
| 4. Stability | `audio_24k` Flips ($k/n$) | 3 / 60 | `results/final/stability_summary.md` | Table 1 row 3 | 3 / 60 | Exact Match |
| 4. Stability | `audio_24k` Flip Rate | 5.00% | `results/final/stability_summary.md` | Table 1 row 3 | 5.00% | Exact Match |
| 4. Stability | `audio_24k` 95% Bootstrap CI | [0.00%, 11.67%] | `results/final/stability_summary.md` | Table 1 row 3 | [0.00%, 11.67%] | Exact Match |
| 4. Stability | `audio_24k` Median $\|\Delta p\|$ | 0.0358 | `results/final/stability_summary.md` | Table 1 row 3 | 0.0358 | Exact Match |
| 4. Stability | `audio_24k` Median CI | [0.0245, 0.0485] | `results/final/stability_summary.md` | Table 1 row 3 | [0.0245, 0.0485] | Exact Match |
| 5. Limits | Text Channel Paired $\Delta \text{AUC}$ | +0.0014 | `text_sensitivity_summary.md` | Table 1 row 1 | +0.0014 | Exact Match |
| 5. Limits | Text Channel $\Delta \text{AUC}$ SD | 0.0133 | `text_sensitivity_summary.md` | Table 1 row 1 | 0.0133 | Exact Match |
| 5. Limits | Text Channel 95% Bootstrap CI | [-0.0120, +0.0144] | `text_sensitivity_summary.md` | Table 1 row 1 | [-0.0120, +0.0144] | Exact Match |
| 5. Limits | SyncNet Modern Fake Duration $r$ | -0.60 | `results/phase8/claims_ledger.csv` | CLM-026, col `ci_95` | r=-0.60 | Exact Match |
| 5. Limits | SyncNet Real Clips Duration $r$ | -0.78 | `results/phase8/claims_ledger.csv` | CLM-026, col `ci_95` | r=-0.78 | Exact Match |
| 5. Limits | Zero-Shot Modern AUC (12/13) | 0.4824 | `results/phase8/claims_ledger.csv` | CLM-015, col `value` | 0.4824 | Exact Match |
| 5. Limits | Zero-Shot Modern AUC (5-fold) | 0.4558 | `results/phase8/claims_ledger.csv` | CLM-016, col `value` | 0.4558 | Exact Match |
| 5. Limits | Chance AUC Baseline | 0.50 | `results/phase8/claims_ledger.csv` | CLM-015 description | 0.50 | Exact Match |
| 6. Figures | Cross-Validation Seeds Evaluated | 20 | `results/final/figures/README.md` | Figure 1 | 20 | Exact Match |
| 6. Figures | Cross-Validation Seeds Range | 42–61 | `results/final/figures/README.md` | Figure 1 | 42-61 | Exact Match |
| 6. Figures | Voice-Clone Median Capture Rate | 75.0% | `results/phase8/cv_20seeds_grouped.csv` | `median(rec_aud_fake)` | 0.75 | Exact Match |
| 6. Figures | Face-Swap Median Capture Rate | 15.0% | `results/phase8/cv_20seeds_grouped.csv` | `median(rec_vid_fake)` | 0.15 | Exact Match |
| 6. Figures | Modern-Fake Median Capture Rate | 28.0% | `results/phase8/cv_20seeds_grouped.csv` | `median(rec_mod_fake)` | 0.28 | Exact Match |
| 6. Figures | Random Review Baseline Line | 30% | `results/final/figures/README.md` | Figure 2 | 30% | Exact Match |
| 6. Figures | PPV at 1% Prevalence | 3.18% | `results/final/figures/make_figures.py` | `make_fig3_ppv_base_rate` | 3.18% | Exact Match |
| 6. Figures | PPV at 5% Prevalence | 14.61% | `results/phase8/claims_ledger.csv` | CLM-009, col `value` | 0.1461 | Exact Match |
| 6. Figures | PPV at 20% Prevalence | 44.83% | `results/final/figures/make_figures.py` | `make_fig3_ppv_base_rate` | 44.83% | Exact Match |
| 7. Defects | `DEFECT-CLONE-001` Target Line | tests/test_vocabulary.py:90 | `results/final/fresh_clone.md` | Line 72 | line 90 | Exact Match |
| 8. Status | System Integrity Checks Passed | 8/8 | `results/final/fresh_clone.md` | Section 2 | 8/8 | Exact Match |
| 8. Status | Claims Ledger Matches | 13 | `results/final/reproduced_numbers.csv` | `status.value_counts()['Match']` | 13 | Exact Match |
| 8. Status | Claims Ledger Mismatches | 0 | `results/final/reproduced_numbers.csv` | `status.value_counts()['Mismatch']` | 0 | Exact Match |
| 8. Status | Claims Ledger Not Reproducible | 16 | `results/final/reproduced_numbers.csv` | `status.value_counts()['Not reproducible']` | 16 | Exact Match |
| 8. Status | Test Suite Total Executed | 27 | test suite execution log | Ran 27 tests | 27 | Exact Match |
| 8. Status | Test Suite Passes | 27 | test suite execution log | OK | 27 | Exact Match |
| 8. Status | Test Suite Failures | 0 | test suite execution log | OK | 0 | Exact Match |
| 8. Status | Test Suite Errors | 0 | test suite execution log | OK | 0 | Exact Match |
| 8. Status | Test Suite Skips | 0 | test suite execution log | OK | 0 | Exact Match |
| 8. Status | Vocabulary Forbidden Words | 0 | `tests/test_vocabulary.py` | test pass | 0 | Exact Match |
| 8. Status | Batch Corpus Clips Verified | 5 | `results/batches/verify_batch_005/queue.csv` | row count | 5 | Exact Match |

---

## 10. Reconciliation Change Log

Every adjustment made to produce this reconciled summary from the draft summary is logged below:

| # | Section | Original Summary Text | Reconciled Summary Text | Rationale & Exact Source |
|:---|:---|:---|:---|:---|
| 1 | **Section 2** | Generic operational label description | Plain-language PPV at 5% prevalence (~15 fakes, ~85 false alarms per 100 flagged clips) and score description as statistical feature similarity | User instruction 7: state PPV at 5% base rate in plain words, describe score as similarity to features of training fakes, keep disclaimer intact. |
| 2 | **Table 3.B** | Listed Balanced Accuracy 68.24% median and 70.00% Seed-42 without explanatory relationship | Retained both figures and added explicit reconciliation note explaining that Seed 42 is one single split realization ($(70.59\% + 69.41\%)/2 = 70.00\%$), while 68.24% is the median across all 20 random split realizations | User instruction 2: confirm medians and seed-42 values against `results/final/threshold_metrics.csv` and explain difference. |
| 3 | **Table 3.C** | CLM-004 listed 45.88% with single Wilson CI without distinguishing median vs. seed-42 | Explicitly labeled 45.88% as both the median across 20 splits (`results/phase8/cv_20seeds_grouped.csv`) and the Seed-42 point value ($39/85$), with Wilson CI [35.70%, 56.42%] attributed specifically to Seed 42 | User instruction 3: label CLM-004 45.88% as median across 20 splits with source file; give Wilson interval for seed 42 separately with source. |
| 4 | **Table 3.C** | CLM-006, CLM-007, CLM-008 listed single percentage without clarifying whether seed-42 or median | Expanded table to include separate columns for Seed-42 Point Values with counts ($29/40$, $2/20$, $8/25$), Seed-42 Wilson CIs, and the 20-Split Medians ($75.0\%$, $15.0\%$, $28.0\%$) with ranges | User instruction 3 & 4: state whether each figure is seed-42 count or split median, and reconcile counts ($2/20, 29/40, 8/25$) with medians ($15\%, 75\%, 28\%$). |
| 5 | **Section 7** | Summarized defects without explicit field-level status matching | Re-verified and confirmed all three defect titles and their status strictly as recorded in `results/final/fresh_clone.md` (all 3 marked **Open**) | User instruction 8: list all three defects with status exactly as recorded in `fresh_clone.md`; do not mark any as fixed. |
| 6 | **Section 8** | Listed reproduction counts (13 Match, 0 Mismatch, 16 Not reproducible) without itemizing non-reproduced claims | Added comprehensive breakdown of all 16 "Not reproducible" rows, detailing their description, ledger value, specific reason for non-reproducibility, and certifying that none is claimed as verified | User instruction 6: list all 16 Not reproducible rows, give reasons, and confirm none appears as verified. |
| 7 | **Section 8** | Test suite count cited as 27 passed | Re-executed full test suite via `unittest discover tests -v` (ran in 177.18s), verified exactly 27 tests executed, 27 passed, 0 failed, 0 errors, 0 skipped | User instruction 5: run full test suite, report exact counts, passes, failures, errors, skips. |
| 8 | **Section 9** | No itemized number audit table embedded in summary | Added complete traceability audit table covering 100+ numeric items matched to file path, row/line, and source value | User instruction 1: provide file path, line or row, value found, and match status for every number in the summary. |
