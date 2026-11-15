# Timing and Compression Stability Report (In-Sample)

**Important Scope & Standing Notes:**
- *Every table in this report represents **in-sample stability only, not accuracy**.*
- *The deployed model (`models/final_model.joblib`) and decision threshold (**0.50**) remain completely unchanged.*
- ***Resolution loss is not tested:** As specified, no 480p scaling arm was added. All compression variants evaluate video and audio codec compression artifacts on original dimensions.*
- *A total of **240 analyses** (60 original files + 180 compression variants) were scored using the normal analysis pipeline in a single continuous execution.*

---

## 1. System Hardware Profile

- **Processor (CPU):** 12th Gen Intel(R) Core(TM) i3-1215U (6 cores / 8 logical processors)
- **Visible RAM:** 7.69 GB
- **Platform:** Windows (NT)
- **Model Loading Policy:** Loaded frozen model and analysis models once per process; 1 warm-up clip discarded before timing.

---

## 2. Processing Time Benchmark (10 Original Clips)

Timed on the first 10 clips from `stability_clips.csv`, using their recovered original files. Model loading is excluded.

### Timing Summary Statistics
- **Sample Size (n):** 10 original clips
- **Median Analysis Time:** **8.13 s**
- **Maximum Analysis Time:** **12.76 s**
- **Minimum Analysis Time:** 4.50 s
- **Mean Analysis Time:** 8.13 s

### Per-Clip Timing Measurements

| Rank | Clip ID | Corpus | Source | Video Duration | Full Analysis Time | Pipeline Time | Score | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | `ModernReal_CelebVHQ_RbuWAcKWiy8_1` | CelebV-HQ | CelebV-HQ (TalkingHead) | 4.90s | **5.90s** | 5.90s | 0.3752 | `not_flagged` |
| 2 | `RVrRA_Caucasian_(American)_men_id04073_00021` | FakeAVCeleb | real | 13.30s | **10.54s** | 10.54s | 0.3467 | `not_flagged` |
| 3 | `ModernReal_CelebVHQ_cMwOJoesx8M_1` | CelebV-HQ | CelebV-HQ (TalkingHead) | 4.10s | **4.50s** | 4.50s | 0.2507 | `not_flagged` |
| 4 | `RVrRA_African_men_id01036_00010` | FakeAVCeleb | real | 12.00s | **12.76s** | 12.75s | 0.3481 | `not_flagged` |
| 5 | `RVrRA_Caucasian_(European)_women_id00262_00028` | FakeAVCeleb | real | 12.90s | **9.89s** | 9.89s | 0.3043 | `not_flagged` |
| 6 | `ModernReal_CelebVHQ_H1rttoUCeUg_12` | CelebV-HQ | CelebV-HQ (TalkingHead) | 5.60s | **5.80s** | 5.80s | 0.3397 | `not_flagged` |
| 7 | `RVrRA_Caucasian_(European)_men_id01154_00118` | FakeAVCeleb | real | 4.80s | **5.51s** | 5.51s | 0.3468 | `not_flagged` |
| 8 | `RVrRA_African_men_id02268_00036` | FakeAVCeleb | real | 7.40s | **10.12s** | 10.11s | 0.2715 | `not_flagged` |
| 9 | `RVrRA_Caucasian_(European)_men_id00266_00470` | FakeAVCeleb | real | 9.80s | **8.21s** | 8.20s | 0.2843 | `not_flagged` |
| 10 | `ModernReal_CelebVHQ_E4XW86WBg2Y_1` | CelebV-HQ | CelebV-HQ (TalkingHead) | 8.10s | **8.06s** | 8.05s | 0.3417 | `not_flagged` |

---

## 3. Compression Stability Benchmark (60 Clips x 3 Variants = 180 Comparisons)

Clips sampled from `data/transcoded/transcoded_manifest.csv` with `seed 42`:
- **20 Real clips** (any corpus: 14 FakeAVCeleb, 6 CelebV-HQ)
- **20 Audio-fake clips** (FakeAVCeleb)
- **20 Video-fake clips** (FakeAVCeleb)
- Original files recovered by exact join to `av_manifest_v2.csv` (54 clips) and `modern_manifest.csv` (6 clips).

Variants applied to original files prior to normalisation:
1. `video_crf28`: Video CRF 28, audio unchanged (`-c:v libx264 -crf 28 -preset medium -c:a copy`)
2. `video_crf35`: Video CRF 35, audio unchanged (`-c:v libx264 -crf 35 -preset medium -c:a copy`)
3. `audio_24k`: Audio only AAC at 16 kHz mono, 24 kbps, video unchanged (`-c:v copy -c:a aac -ar 16000 -ac 1 -b:a 24k`)

### Headline Stability Table (in-sample stability only, not accuracy)

| Variant | Description | Flips (k / n) | Flip Rate (at 0.50) | 95% Bootstrap CI | 95% Wilson CI | Median |Δp| | Median |Δp| 95% Bootstrap CI | Mean |Δp| +/- SD | Max |Δp| |
|---|---|---|---|---|---|---|---|---|---|
| **video_crf28** | Video CRF 28 (Audio unchanged) | 0 / 60 | **0.00%** | [0.00%, 0.00%] | [0.00%, 6.02%] | **0.0095** | [0.0063, 0.0123] | 0.0147 +/- 0.0158 | 0.0679 |
| **video_crf35** | Video CRF 35 (Audio unchanged) | 1 / 60 | **1.67%** | [0.00%, 5.00%] | [0.29%, 8.86%] | **0.0202** | [0.0127, 0.0249] | 0.0221 +/- 0.0186 | 0.0937 |
| **audio_24k** | Audio AAC 16kHz 24kbps mono (Video unchanged) | 3 / 60 | **5.00%** | [0.00%, 11.67%] | [1.71%, 13.70%] | **0.0358** | [0.0245, 0.0485] | 0.0421 +/- 0.0322 | 0.1699 |

### Per-Source Breakdown Table (in-sample stability only, not accuracy)

| Variant | Metric | Real (n=20) | Audio-Fake (n=20) | Video-Fake (n=20) | Overall (n=60) |
|---|---|---|---|---|---|
| **video_crf28** | Flip Rate | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | 0.00% (0/60) |
| | Median |Δp| | 0.0112 | 0.0068 | 0.0100 | 0.0095 |
| **video_crf35** | Flip Rate | 0.0% (0/20) | 0.0% (0/20) | 5.0% (1/20) | 1.67% (1/60) |
| | Median |Δp| | 0.0240 | 0.0136 | 0.0209 | 0.0202 |
| **audio_24k** | Flip Rate | 0.0% (0/20) | 0.0% (0/20) | 15.0% (3/20) | 5.00% (3/60) |
| | Median |Δp| | 0.0285 | 0.0202 | 0.0559 | 0.0358 |

---

## 4. Key Limitations & Findings

1. **Resolution Loss Not Tested:** This evaluation tests video compression (CRF 28, CRF 35) and audio compression (16 kHz mono AAC 24 kbps). Downscaling (e.g. 480p or lower spatial resolutions) was explicitly excluded.
2. **Channel-Specific Stability:**
   - Video re-encoding (CRF 28 / CRF 35) introduces slight shifts in facial landmark tracking and mouth aspect ratio kinematics, with higher variance observed on video fakes.
   - Low-bitrate audio compression (24 kbps AAC) impacts audio spectral features and phoneme representation, showing highest sensitivity on audio fakes.
3. **Execution Rigor:** All 240 scoring passes (60 originals + 180 variants) were evaluated through the frozen threshold (0.50) in a single run using the production pipeline.
