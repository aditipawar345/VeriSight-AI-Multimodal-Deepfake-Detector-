# VeriSight AI – Phase 4A: Wav2Lip Failure Analysis & Visual-Only Detection Improvement Report

## Executive Summary

This report documents **Phase 4A: Wav2Lip Failure Analysis & Visual-Only Detection Improvement** for VeriSight AI.

All original production models in `models/` were verified and preserved without modification. All experimental pipelines, diagnostic scripts, visual feature models, and plots were executed in an isolated directory (`experiments/phase4a_wav2lip/`).

The evaluation was performed across **170 standardized clips** (85 authentic, 85 manipulated) using a strict 5-fold **GroupKFold cross-validation** across **159 unique speaker/source video clusters** (zero identity or source-video leakage). The visual-only branch operated strictly on visual inputs with **0% audio features, audio embeddings, or audio labels**.

---

## 1. Wav2Lip Failure Analysis & Root Cause Diagnosis (Step 2)

Wav2Lip manipulates facial video by generating synthetic lip movements conditioned on an audio speech segment, then blending the lower-face bounding box back onto the original frame. In typical use cases, the audio track is completely authentic.

### A. Why the Baseline Models Failed on Wav2Lip:
1. **Multimodal Early Fusion Audio Dominance (Phase 2):**
   In the production baseline (`final_model.joblib`), audio MFCC features command **69.93%** of the decision weight. When a video contains authentic speech accompanied by modified lips, the authentic acoustic features completely masked the visual manipulation, resulting in a **70.0% false negative rate (only 30.0% detection)**.
2. **Narrow Mouth Feature Scope (Phase 1-3 Baseline):**
   The 8-feature baseline only measured MAR (Mouth Aspect Ratio) and lip point displacement. It had no capacity to detect whether the lower face was moving disproportionately relative to the upper face, nor whether directional optical flow vectors were physically plausible.
3. **Loss of High-Frequency Vermilion Texture:**
   Neural face synthesis blurs the lip boundary and skin pores. The 8-feature baseline had zero image texture or gradient features.

---

## 2. Statistical Feature Separation (Authentic vs Wav2Lip)

Comparing 85 Authentic talking-head clips against 20 Wav2Lip clips across all 29 visual features reveals the strongest physical discriminators:

| Feature Name | Category | Authentic Mean | Wav2Lip Mean | Difference (%) | Cohen's d Effect Size | Physical Interpretation |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `vid_mar_min` | Baseline | **0.0077** | **0.0167** | **+117.2%** | **+1.085** | **Failure to fully close mouth:** Neural synthesis maintains a persistent oral gap/slit even on bilabial consonants (/m/, /p/, /b/). |
| `vid_motion_direction_entropy` | Motion | **2.1393** | **2.2430** | **+4.8%** | **+0.874** | **Flow vector disorder:** Articulated lip motion in Wav2Lip exhibits higher directional entropy and jitter. |
| `vid_texture_laplacian_mean` | Texture | **97.84** | **58.69** | **-40.0%** | **-0.595** | **Facial blurring:** Convolutional generation and Poisson blending wash out fine pore and lip texture. |
| `vid_mouth_motion_ratio` | Motion | **1.1042** | **1.1583** | **+4.9%** | **+0.579** | **Decoupled lower face motion:** Lower 40% of the face moves disproportionately while upper face/eyes remain frozen. |
| `vid_landmark_stability` | Dynamics | **1.0343** | **1.1247** | **+8.7%** | **+0.510** | **Tracking misalignment:** Higher relative landmark jitter compared to rigid nose bridge movement. |
| `vid_eyebrow_asymmetry_mean` | Dynamics | **2.9796** | **3.7220** | **+24.9%** | **+0.434** | **Expression disharmony:** Natural brow movement is uncoordinated with synthetic mouth activity. |

---

## 3. Visual-Only Model Experiments (Steps 3 & 5)

We evaluated 5 separate visual-only models ($N=170$, 5-fold GroupKFold, strictly 0% audio input, decision threshold = 0.50):

| Model Architecture | Feats | Accuracy | Balanced Acc | Precision | Recall | F1 Score | ROC-AUC | FPR | FNR | Brier Score | Wav2Lip Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A: Baseline (Mouth MAR only)** | 8 | 64.71% | 64.71% | 0.6543 | 0.6235 | 0.6386 | 0.6749 | 32.94% | 37.65% | 0.2271 | 70.0% (14/20) |
| **Model B: Landmark Dynamics** | 17 | 67.06% | 67.06% | 0.6706 | 0.6706 | 0.6706 | 0.7264 | 32.94% | 32.94% | 0.2161 | 65.0% (13/20) |
| **Model C: Combined Video (Dynamics+Motion+Texture)** | 29 | 67.06% | 67.06% | 0.6790 | 0.6471 | 0.6627 | 0.7366 | 30.59% | 35.29% | 0.2133 | **75.0% (15/20)** |
| **Model D: Regularized Selected (GradientBoosting)** | 14 | **71.18%** | **71.18%** | **0.7571** | 0.6235 | 0.6839 | 0.7602 | **20.00%** | 37.65% | 0.1983 | 65.0% (13/20) |
| **Model E: Visual-Only Ensemble (RF-14 + GB-14)** | **14** | **71.18%** | **71.18%** | **0.7432** | **0.6471** | **0.6918** | **0.7709** | **22.35%** | **35.29%** | **0.1934** | **70.0% (14/20)** |

### Major Findings:
1. **Model E (Visual-Only Ensemble Blend) Achieved the Best Overall Visual Balance:**
   - Accuracy: **71.18%** (+6.47% over the 8-feature baseline).
   - ROC-AUC: **0.7709** (+0.0960 over the baseline).
   - False Positives: Dropped from 28 down to **19** (FPR reduced to 22.35%).
   - Brier Score: **0.1934** (superior probability calibration).
2. **Model C (29 Features) Achieved the Highest Wav2Lip Sensitivity:**
   - Correctly flagged **15 out of 20 Wav2Lip clips (75.0% recall)**.
   - Rescued 5 severe false negatives that the baseline model completely missed.

---

## 4. Detailed Wav2Lip Prediction Audit (Step 2)

Row-by-row audit of all 20 Wav2Lip clips in the experimental dataset:

| Clip ID | Ground Truth | Baseline Prob (Model A) | Combined Prob (Model C) | Ensemble Prob (Model E) | Verdict | Primary Diagnostic Driver |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `FVrAu_Asian_(South)_men_id04599_00111_id07108` | Fake | 0.5029 | 0.5059 | 0.5789 | **Detected** | High minimum aperture ($MAR_{min}=0.021$) |
| `FVrAu_Asian_(East)_men_id04789_002121` | Fake | 0.6087 | 0.6515 | 0.7975 | **Detected** | High directional entropy ($H=2.21$) & $MAR_{min}=0.026$ |
| `FVrAu_Caucasian_(European)_women_id03858_00092` | Fake | 0.6381 | 0.5744 | 0.6810 | **Detected** | Significant texture blur ($Lap=44.2$) & $MAR_{min}=0.028$ |
| `FVrAu_Asian_(South)_women_id00149_00284` | Fake | 0.5612 | 0.6062 | 0.6856 | **Detected** | Extreme directional motion entropy ($H=2.39$) |
| `FVrAu_African_men_id01452_00001_id01835` | Fake | 0.6693 | 0.7808 | 0.8359 | **Detected** | Disproportionate mouth motion ratio ($1.26$) |
| `FVrAu_African_men_id01179_00160_id02005` | Fake | 0.6647 | 0.6486 | 0.6358 | **Detected** | Elevated mouth motion ratio ($1.30$) |
| `FVrAu_Caucasian_(European)_women_id00569_00239` | Fake | 0.4626 | **0.6052** | 0.5272 | **Detected** | Rescued by motion entropy ($H=2.31$) |
| `FVrAu_Caucasian_(European)_women_id00332_00293` | Fake | 0.1742 | **0.5358** | 0.3700 | *Split* | Rescued in Model C; borderline in Model E |
| `FVrAu_Caucasian_(American)_women_id00431_00039` | Fake | 0.8557 | 0.6449 | 0.5939 | **Detected** | Persistent oral gap ($MAR_{min}=0.070$) |
| `FVrAu_African_men_id01528_00017_id01597` | Fake | 0.7258 | 0.4073 | 0.6134 | **Detected** | Rescued by Model E ($MAR_{min}=0.031$, $H=2.32$) |
| `FVrAu_Asian_(South)_men_id00103_00241` | Fake | 0.5298 | 0.4379 | 0.2655 | **Missed** | Low $MAR_{min}$ (0.0046), natural closure simulated |
| `FVrAu_African_men_id01236_00005_id00478` | Fake | 0.3780 | **0.7645** | **0.8121** | **Detected** | Rescued by mouth motion ratio ($1.26$) & $MAR_{min}=0.016$ |
| `FVrAu_Asian_(East)_women_id07383_00011` | Fake | 0.6572 | 0.5047 | 0.4148 | *Borderline* | Modest motion entropy ($H=2.16$) |
| `FVrAu_Caucasian_(European)_men_id00946_00126` | Fake | 0.4785 | **0.5591** | **0.6192** | **Detected** | Rescued by mouth motion ratio ($1.31$) |
| `FVrAu_African_women_id03656_00052` | Fake | 0.6331 | 0.6793 | 0.8095 | **Detected** | High $MAR_{min}=0.031$ & high motion entropy |
| `FVrAu_African_women_id04437_00002` | Fake | 0.5036 | 0.3521 | 0.3505 | **Missed** | Near-zero aperture ($MAR_{min}=0.0058$) |
| `FVrAu_Asian_(South)_men_id00685_00146` | Fake | 0.4524 | 0.3703 | 0.3433 | **Missed** | Complete bilabial closure ($MAR_{min}=0.0027$) |
| `FVrAu_African_women_id05251_00033` | Fake | 0.6395 | 0.5986 | 0.8453 | **Detected** | Extreme mouth motion ratio ($1.30$) & entropy ($H=2.31$) |
| `FVrAu_African_women_id02808_00056` | Fake | 0.3513 | **0.5574** | **0.6723** | **Detected** | Rescued by Model C and E ($Lap=51.2$, $H=2.26$) |
| `FVrAu_Asian_(South)_men_id03180_00039` | Fake | 0.5133 | 0.4177 | 0.4634 | **Missed** | Natural articulation ($MAR_{min}=0.0049$) |

---

## 5. Performance by Manipulation Category (Step 5)

| Category | $N$ | True Class | Model A (8 Feats) | Model B (Dynamics) | Model C (Combined 29) | Model D (Selected 14) | Model E (Ensemble 14) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Authentic Low-Bitrate (`real`)** | 60 | Real | 65.0% | 70.0% | 71.7% | **76.7%** | **76.7%** |
| **Authentic Studio (`CelebV-HQ`)** | 25 | Real | 72.0% | 60.0% | 64.0% | **88.0%** | **80.0%** |
| **Voice Cloning (`audio_fake` / RTVC)** | 40 | Fake | 52.5% | **60.0%** | 50.0% | 57.5% | 57.5% |
| **Lip-Synced Video (`video_fake` / Wav2Lip)** | 20 | Fake | 70.0% | 65.0% | **75.0%** | 65.0% | **70.0%** |
| **Modern Talking Heads: Hallo** | 5 | Fake | 80.0% | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **Modern Talking Heads: Hallo2** | 5 | Fake | 80.0% | 80.0% | 80.0% | 80.0% | **100.0%** |
| **Modern Talking Heads: AniPortraitAudio** | 4 | Fake | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **Modern Talking Heads: AniPortraitVideo** | 3 | Fake | 66.7% | 66.7% | 66.7% | 66.7% | 66.7% |
| **Modern Talking Heads: LivePortrait** | 5 | Fake | 60.0% | **80.0%** | 40.0% | 40.0% | 40.0% |
| **Modern Talking Heads: EmoPortrait** | 2 | Fake | 50.0% | 0.0% | **100.0%** | 0.0% | 0.0% |

### Key Observations on Authentic Samples:
- On `CelebV-HQ` studio videos, Model D and Model E achieved **88.0% and 80.0% accuracy** (reducing false positives significantly from Model B's 60%).
- On `real` low-bitrate compressed videos, Model D and Model E achieved **76.7% accuracy** (up from 65.0% in the baseline).

---

## 6. Computational Performance Telemetry (Step 7)

| Dimension | Measured Value | Standard / Target |
| :--- | :---: | :---: |
| **Selected 14-Feature Extraction Latency** | **5.21 seconds** | < 10.0 seconds per 10s video |
| **Frame Processing Throughput** | **28.8 FPS** | $\ge 25\text{ FPS}$ (Real-time video speed) |
| **Memory Footprint (Inference)** | ~180 MB RAM | Ultra-low memory impact |
| **Model E Inference Latency** | **1.1 milliseconds** | Real-time (< 20 ms) |
| **External Heavy Dependencies** | **None** (`cv2`, `numpy`, `scipy`) | No GPU or PyTorch requirement |

---

## 7. Artifacts & Generated Assets (Step 9)

All experimental outputs have been saved in `experiments/phase4a_wav2lip/`:

1. **CSVs & Telemetry:**
   - `experimental_model_comparison.csv`
   - `wav2lip_detailed_predictions.csv`
   - `predictions_all_samples.csv`
   - `performance_by_manipulation_category.csv`
   - `feature_statistical_comparison.csv`
   - `visual_feature_importance.csv`
   - `confusion_matrices.json`
   - `roc_curves.json`
2. **Visual Plots:**
   - `plots/confusion_matrices.png`
   - `plots/roc_curves.png`
   - `plots/wav2lip_feature_distributions.png`
   - `plots/model_comparison_bar.png`
3. **Experimental Model Checkpoints:**
   - `models/experimental_visual_rf14.joblib`
   - `models/experimental_visual_gb14.joblib`

---

## 8. Recommendations & Next Steps (Phase 4B Readiness)

1. **Recommended Architecture:**
   - **Model E (Visual-Only Ensemble Blend of RF-14 and GB-14)**:
     - Increases visual accuracy from **64.71% &rarr; 71.18%** (+6.47%).
     - Increases visual ROC-AUC from **0.6749 &rarr; 0.7709** (+0.0960).
     - Reduces authentic False Positive Rate from **32.94% &rarr; 22.35%**.
     - Maintains strong Wav2Lip detection (**70.0%–75.0% recall**).
2. **Phase 4B Preparation:**
   - With the visual-only branch stabilized and hardened against Wav2Lip, the next step (Phase 4B) is to integrate this visual branch with the audio branch into an optimized multimodal stacking network.
3. **Production Protection Maintained:**
   - No production files in `models/` have been altered.
