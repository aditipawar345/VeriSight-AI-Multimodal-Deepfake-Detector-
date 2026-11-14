# Phase 8 Analysis Plan (Pre-Registration)

**Written:** 2026-10-12  
**Status:** Pre-registered — do not modify after execution begins. Log all deviations in `docs/deviations.md`.

---

## 0. Baseline Reproduction

Before any experiment, re-run the Phase 7 parity test and original random 5-fold CV (seed 42) on `data/transcoded/fusion_features_transcoded.csv` using the frozen `models/final_model.joblib`.  
**Acceptance criterion:** Accuracy = 66.47% ± 6.06% (the stored 5-fold CV figures). If this fails to reproduce within ±2%, stop and diagnose before proceeding.  
**Note:** The Phase 7 model reports 72.5% ± 9.0% on a 48-feature RF trained fresh (not frozen model scoring). The frozen model scores the training data. We will separately (a) report the stored CV numbers, and (b) re-run fresh training to confirm reproducibility.

---

## 1. Primary Metric

**Speaker-grouped balanced accuracy** from `StratifiedGroupKFold` (5 folds, seed 42) on the balanced 48-feature set.  
Balanced accuracy = mean(recall per class). Reported with 95% cluster bootstrap CI (2,000 resamples over speaker groups).

## 2. Secondary Metrics

- Area under ROC curve (AUC), with 95% bootstrap CI.  
- Per-type accuracy (real, audio_fake, video_fake) with 95% Wilson CIs.  
- False positive rate (FPR) on real clips, with 95% Wilson CI.  
- Balanced accuracy on answered clips only (within abstain band).

---

## 3. Task-by-Task Pre-Registration

### Task 1 — Speaker-Grouped Evaluation

**Speaker extraction rule:** From each `clip_id`, extract all substrings matching `id\d{5}`. A clip's speaker set is the union of those tokens.  
**Group formation:** Connected components — two clips are linked if they share any speaker ID. If the largest component contains more than 30% of clips, fall back to source-speaker grouping (folder-level ID only) and report the leakage as a limitation.  
**CV setup:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. Stratify on binary label (real/fake).  
**Comparator:** Original random 5-fold CV (same RF, seed 42).  
**Output:** `results/phase8/cv_random_vs_grouped.csv` with columns: method, fold, accuracy, balanced_accuracy, auc, n_train, n_test.

**CelebV-HQ / TalkingHeadBench speaker linkage:** These corpus filenames do not encode speaker IDs in `id\d{5}` format. They are treated as singleton groups (each clip is its own group). This assumption is reported as a limitation. No cross-corpus speaker linkage is claimed.

### Task 2 — LOGO Leakage Fix

**Pre-fix LOGO procedure:** The original LOGO held-out the generator; modern reals (CelebV-HQ) were all in training. This inflates real accuracy to 100% because the model never needs to generalize to unseen real examples.

**Fixed procedure:**
1. Split CelebV-HQ reals into two halves using seed 42 (12 train, 13 test) before any LOGO fold.
2. In each LOGO fold: held-out generator fakes + held-out half of CelebV-HQ reals = test set. Training uses FakeAVCeleb + other TalkingHeadBench generators + training half of CelebV-HQ.
3. The single "additional_dataset" clip: identify its generator; if unresolvable, drop it and log the drop in `docs/deviations.md`.
4. Per generator: fake recall, real accuracy (on held-out CelebV-HQ only), balanced accuracy — all with 95% Wilson CIs.
**Output:** `results/phase8/logo_fixed.csv`.

### Task 3 — Balanced Enlarged Dataset

**Pre-registered sampling targets (deviation from Phase 8 spec, user-approved):**
- 300 real (RealVideo-RealAudio)  
- 75 audio_fake (RealVideo-FakeAudio) — balanced 1:1 audio:video  
- 75 audio+video_fake (FakeVideo-FakeAudio)  
- 150 video_fake (FakeVideo-RealAudio)  

**Rationale for deviation:** The original Phase 8 target was 100/100/100 fake split. User pre-approved rebalancing to 75/75/150 to achieve audio_fake:video_fake ratio of 1:1 (150 audio-manipulated vs 150 video-manipulated). Logged in `docs/deviations.md`.

**Sampling rule:** Seed 42. Stratify by speaker group (for FakeAVCeleb speakers) and by ethnicity×gender folder (where present). Existing 120 transcoded FakeAVCeleb clips are reused with their existing features — no re-extraction. New clips are transcoded through `normalize_video()` and features extracted fresh.

**Feature processing rule:** All clips use Phase 7 transcoded features. No mixing of raw vs transcoded features in any single model.

**Manifest:** `data/manifests/manifest_v3.csv` with columns: clip_id, speaker_group, label, fake_type, corpus, ethnicity, gender, duration_s, face_coverage, transcoded_path, feature_path.

**Output:** `results/phase8/task3_balanced_cv.csv`.

### Task 4 — Corpus and Processing-History Controls

**A. Corpus provenance check:**  
Grouped CV to separate FakeAVCeleb reals from CelebV-HQ reals (both ground-truth real). Metric: balanced accuracy vs majority baseline (70.6%). If balanced accuracy > 60%, report as a confirmed corpus confound.

**B. Double-processing control:**  
Apply `normalize_video()` a second time to real clips. Re-extract 48 features. Score with frozen `final_model.joblib`. Compare flagged-as-fake rate (single-processed vs double-processed). Report both rates with Wilson CIs.  
**Decision rule:** If double-processed clips are flagged more often (upper CI bound of single < lower CI bound of double), label as "model detects processing history." Otherwise label as "no significant effect detected."

**C. Feature AUC audit:**  
Compute per-feature AUC (one-vs-all) under grouped CV. Features with AUC > 0.70 are listed. Retrain RF (without those features) and report balanced accuracy cost. Features are dropped from the audit model only if the pre-registered analysis so specifies; the 48-feature baseline remains unchanged.

**Output:** `results/phase8/task4_corpus_controls.csv`.

### Task 5 — Video Representation Comparison

**V0:** Existing 8-dim MAR kinematics (baseline).  
**V1:** ResNet-50 (ImageNet, frozen) embeddings. 16 evenly-spaced valid frames per clip (frames where face was tracked). Crop face using MediaPipe landmark bounding box, resize to 224×224. Pool mean and std of the 2048-dim penultimate layer → 4096-dim. Reduce with PCA to retain 95% variance (fit inside CV training folds only). Logistic regression with L2 regularisation, C chosen by nested 5-fold CV on training folds.  

**V2:** SyncNet — attempt if setup completes within one day. Document outcome either way.

**Comparison:** Grouped CV balanced accuracy and AUC for V0, V1, V2. Paired bootstrap (2,000 resamples over speaker groups) to test if best video representation + audio beats audio-only.  
**Adoption rule:** Adopt new video representation only if the 95% CI for the improvement in grouped balanced accuracy excludes zero. Otherwise keep MAR and report null result.

**Output:** `results/phase8/task5_video_representations.csv`.

### Task 6 — Pre-registered Ablations

**Text ablation:** Compare (audio + video, 40 feats) vs (audio + video + text, 48 feats) under grouped CV and fixed LOGO. Text is retained only if removing it does not lower grouped balanced accuracy beyond its CI (i.e., the CI of the difference includes negative values). The 48-feature baseline from Phase 7 stands unless this analysis triggers the removal rule.

**Fusion vs single modality:** McNemar's test on grouped out-of-fold predictions comparing fusion vs audio-only, video-only, and text-only. Report chi-square and p-value. Use Bonferroni correction for 3 comparisons (threshold: p < 0.0167).

**Output:** `results/phase8/task6_ablations.csv`.

### Task 7 — Coverage and Error Rates by Group

**Groups:** FakeAVCeleb clips have race and gender metadata. Report by ethnicity × gender for FakeAVCeleb. Mark groups with n < 30 clips as "insufficient sample."

**Metrics per group:** False positive rate (FPR), false negative rate (FNR), balanced accuracy, with 95% Wilson CIs.

**Face tracking coverage:** Report median face_tracked_ratio by corpus, label, and demographic group. Flag systematic differences as potential confounds.

**Fairness paragraph:** Written according to what the data supports. Will not claim group fairness, only report observed disparity.

**Output:** `results/phase8/task7_error_by_group.csv`.

### Task 8 — Robustness and In-the-Wild False Positives

**Compression test subset:** Stratified 60-clip held-out set (20 real, 20 audio_fake, 20 video_fake) sampled with seed 42. Model stays frozen.  
Re-encode conditions: CRF 28, CRF 35, 480p (scale=-2:480 CRF 28), messaging (480p CRF 32, 16 kHz mono audio ~24 kbps AAC).  
Metric: AUC and balanced accuracy at each condition. Compare against clean.

**Benign perturbations** (same 60-clip subset): ±3 dB gain, 30 dB SNR Gaussian noise (audio only), single-frame drop (first frame). Metric: prediction flip rate (how often the verdict changes). Labelled "sensitivity analysis," not adversarial robustness. Adversarial robustness is explicitly out of scope.

**Language:** Whisper language detection on all clips. Report counts per language. Any language under 30 clips: "not evaluated."

**In-the-wild FP rate:** Score all clips placed in `data/in_the_wild_real/` with frozen model. Report FPR with 95% Wilson CI. If n=0, report "no clips provided." If none flagged, report upper Wilson CI bound, not zero.

**Output:** `results/phase8/task8_robustness.csv`, `results/phase8/task8_wild_fp.csv`.

### Task 9 — Engineering and Model Card

**Load test:** 10 requests with 4 concurrent. Record p50 and p95 latency (s), peak RSS memory (MB). Confirm temp directories are removed after each request.

**Privacy:** Audit what is stored/logged. Document that face landmarks and voice audio are personal data under GDPR Article 4(1).

**Model card update:** Retrain final model on full manifest_v3 per pre-registered rule (speaker-grouped CV selects the model). Update `models/final_model_meta.json` with Phase 8 metrics. Explicitly state that any modern-set numbers from the final model are in-sample.

**Output:** `results/phase8/task9_load_test.csv`, updated `models/final_model_meta.json`.

---

## 4. Pre-registered Decision Rules

| Situation | Rule |
|---|---|
| Largest speaker group > 30% of clips | Fall back to source-speaker grouping; report remaining leakage |
| Text ablation: removing text lowers grouped balanced accuracy within CI | Keep text features |
| Text ablation: removing text improves or is neutral outside CI | Remove text, retrain, this becomes the final production model |
| New video representation CI for improvement excludes zero | Adopt new representation |
| New video representation CI includes zero | Keep MAR, report null result |
| Double-processing: flag rate significantly higher (CIs non-overlapping) | Label "model detects processing history" |
| LOGO recall CI at 30% budget does not sit above 30% | Do not proceed to Phase 9 triage claims |

---

## 5. What Becomes Final

The final model used in Phase 9 is the one selected by the grouped CV text ablation rule (Task 6). If text is retained: 48-feature RF trained on manifest_v3. If text is dropped: 40-feature RF trained on manifest_v3.

`models/final_model.joblib` (Phase 7) remains the **comparator** throughout Phase 8. It is not overwritten until the end of Task 9.

---

## 6. Prohibited Actions

- No feature, threshold, or hyperparameter tuned on a test fold.  
- No use of the AI-generated test video or any demo video for training, tuning, or threshold selection.  
- No use of the words "generalizes," "detects deepfakes," or "production-ready" in any output file.  
- No downloading gated datasets without prior user approval.
