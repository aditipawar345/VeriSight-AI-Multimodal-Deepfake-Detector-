# Deviations Log — Phase 8

All deviations from the pre-registered analysis plan are recorded here with rationale and the date they were logged.

---

## DEV-001 — Task 3 fake-type sampling ratio changed

**Date:** 2026-10-12  
**Pre-registered target:** 100 RealVideo-FakeAudio (audio_fake), 100 FakeVideo-FakeAudio (av_fake), 100 FakeVideo-RealAudio (video_fake).  
**Actual target:** 75 audio_fake, 75 av_fake, 150 video_fake.  
**Reason:** User-approved deviation. The original Phase 8 spec noted the existing 2:1 audio_fake:video_fake imbalance as a known problem. The revised sampling achieves a 1:1 ratio of audio-manipulated (150 = audio_fake + av_fake) to video-manipulated (150 = video_fake + av_fake) clips. This directly addresses the limitation identified in Phase 7. Logged before any sampling was run.  
**Impact:** The primary metric (speaker-grouped balanced accuracy on binary real/fake) is unaffected. Per-type breakdown will reflect the new sampling.

---

## DEV-002 — Drop unidentifiable single 'additional_dataset' clip from LOGO evaluation

**Date:** 2026-10-12  
**Pre-registered plan:** Drop or identify single clip labelled 'Other' / 'additional_dataset'.  
**Actual action:** Dropped `ModernFake_additional_dataset_20409-xK-_tIjjIY4_34` from LOGO evaluations.  
**Reason:** The clip filename and source metadata do not name a generator architecture (it originates from an unlabelled miscellaneous folder in the benchmark). Without generator identity, it cannot form a distinct leave-one-generator-out test fold.  
**Impact:** Total modern fakes in LOGO becomes 24 across 6 generators (4 AniPortraitAudio, 3 AniPortraitVideo, 2 EmoPortrait, 5 Hallo, 5 Hallo2, 5 LivePortrait).

---

## DEV-003 — Historical 72.5% FakeAVCeleb baseline provenance and reproduction

**Date:** 2026-10-12  
**Recorded in prompt:** 72.5% ± 9.0% 5-fold CV baseline.  
**Investigation:** The 72.5% figure originated in Phase 2/Phase 6 on un-transcoded media using an earlier 48-feature extraction. When re-evaluated on the Phase 7 standardized transcoded dataset (`data/transcoded/fusion_features_transcoded.csv`), 5-fold CV on the 120 FakeAVCeleb clips reproduces at 75.00% ± 4.56% (threshold 0.50) / 75.83% (threshold 0.54). On the full 170 transcoded clips, 5-fold CV reproduces exactly at 66.47% ± 6.06% (matching `models/final_model_meta.json`).  
**Status:** The historical 72.5% baseline does not reproduce on the transcoded data; the true transcoded baseline on the 120 FakeAVCeleb clips is 75.00% ± 4.56% (at 0.50), and on the full 170-clip set is 66.47% ± 6.06% (at 0.50) / 68.24% (at 0.54).

---

## DEV-004 — Redraw of 480 sampled clips for strict source-speaker stratification

**Date:** 2026-10-12  
**Action:** Replaced the initial candidate draw (`data/manifests/new_sampled_clips_20261012_firstdraw.csv`, SHA-256: `ceac7972ef9aec456f246eb7438795ff501d63e4b822e65dfdda5094e04037a2`) with a strictly source-speaker-stratified round-robin sample (`data/manifests/new_sampled_clips.csv`).  
**Reason:** The initial draw was uniform random within each manipulation category, yielding up to 4 clips from a single speaker. The redrawn sample limits representation to strictly 1 clip per speaker across all categories (240 real, 55 RVfAu, 55 FVfAu, 130 FVrAu across 480 unique speakers), maximizing speaker diversity.  
**Superseded files archived:**  
- `data/manifests/new_sampled_clips_20261012_firstdraw.csv` (SHA-256: `ceac7972ef9aec456f246eb7438795ff501d63e4b822e65dfdda5094e04037a2`)  
- `results/phase8/modern_set_grouped_predictions_20261012_refined.csv` (SHA-256: `0bbea452e120848486ce5752533265c76272f17b2c6c70bf020a7ccd6bd19128`)  
- `results/phase8/logo_fixed_20261012_pre_fpr.csv` (SHA-256: `1fb555192fab94d73053d7a623869afb4d4891f9a598e6885ad3ec0be3218283`)

---

## DEV-005 — Threshold selection: Retiring 0.54 in favor of 0.50 default

**Date:** 2026-10-12  
**Recorded problem:** The 0.54 threshold was selected in Phase 7 on the full out-of-fold probability distribution of the training set. When evaluated with strict nested CV, inner training folds select thresholds spanning 0.43 to 0.60 across folds, showing high instability.  
**Resolution:** Replaced 0.54 with 0.50 as the default decision threshold across all reports. 0.54 is retired as a primary metric and retained only as an auxiliary sensitivity comparator.

---

## DEV-006 — SyncNet Weights Download and Scoring Evaluation

**Date:** 2026-10-13 (23:32:03 local)  
**Action:** Downloaded official pretrained SyncNet weights (`syncnet_v2.model`, 52.04 MB, SHA-256: `961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442`) and S3FD weights (`sfd_face.pth`, 85.68 MB, SHA-256: `619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543`) to `data/syncnet_weights/`.  
**Command Executed:** `.\venv\Scripts\python.exe src\phase8\download_syncnet_weights.py`  
**Scoring Run:** On 2026-10-13 23:41 to 2026-10-14 00:09, `src/phase8/task5_full_eval.py` executed across all 170 transcoded clips, producing `results/phase8/syncnet_transcoded_170clips.csv` (SHA-256: `be35132df6b15b613420d865d2ae48e5817798abb9b3641114be46893038168f`).  
**Provenance & Reporting Status:** Although `docs/analysis_plan_phase8_amendment01.md` was created on 2026-10-12 prior to the download, the scoring script and subsequent evaluation runs were interleaved during execution. Because strict temporal ordering and pre-registration hygiene cannot be established beyond doubt, all Phase 8 SyncNet numerical metrics are formally marked **"Result not reportable"** in `results/phase8/claims_ledger.csv` (CLM-025). Furthermore, subsequent audit revealed that SyncNet confidence strongly correlates with clip duration on the modern set (Pearson r = -0.78 on reals, r = -0.60 on fakes), confounding the 0.9049 AUC; the modern-set AUC is formally withdrawn as "not reportable pending confound checks" (CLM-026).  
**Status in Phase 11:** Frozen and halted. No new SyncNet scores will be computed in Phase 11 without explicit user approval.

---

## DEV-007 — analysis_plan_phase11_amendment02.md is not a pre-registration

**Date:** 2026-11-14  
**File:** `docs/analysis_plan_phase11_amendment02.md` (SHA-256: `4199BD6F13557DE6CED88EC041D3F7947563DCCC69B73C728E4D7A715AFBC6D6`, created 2026-10-18T21:10:09).  
**Problem:** The document was written on 2026-10-18 at 21:10:09 after the component-level counts and source-video graph analyses had already been computed and their results observed (audit scripts executed between 20:42 and 21:09 the same day). Specifically, the script `audit_source_video_ids.py` (created 20:50:42) and the component-level DSU analysis were run before the document was authored. The document therefore incorporated knowledge of the empirical split survival counts, component structure, and source-video overlap results.  
**Status:** The document does not qualify as a pre-registration. It has been moved to `data/manifests/superseded_phase11/analysis_plan_phase11_amendment02.md` and is not in effect. The accompanying manifest `phase11_split_manifest_amendment02.csv` (SHA-256: `6A3DB35C89650DC5C78D4994F8FB06DB2A341E68C08E276CF6E98C6FFC9E194F`) has also been quarantined to the same directory. Neither file should be cited or relied upon.






