# Phase 11 — Amendment 02: Pre-Registration Under Strict Untouched Speaker Definition

**Status:** Pre-registered  
**Date:** 2026-10-18  
**Precedes:** Any model training, feature extraction, weight download, or final test evaluation.  
**Supersession Notice:** This amendment **supersedes nothing**. `docs/analysis_plan_phase11.md` and `docs/analysis_plan_phase11_amendment01.md` remain valid and in effect.

---

## 1. Untouched Speaker Definition (Pre-Registered Primary)

Under this amendment, the primary protocol is pre-registered strictly under **Definition A-strict**:
- **Definition A-strict ("Used"):** An identity is defined as "used" if and only if any clip featuring that identity entered any model's training, validation, or test data; any hyperparameter tuning or threshold selection; or any reported metric in Phases 1–10.
- In Phases 1–10, the only clips entering any model, CV fold, or metric were the **170 transcoded clips** (`data/transcoded/fusion_features_transcoded.csv`), containing **144 unique speaker identities**.
- The 48 clips extracted from the 480 candidate draw (`data/manifests/new_extracted_features.csv`) and the 20 hash-check files never entered any model, validation split, threshold selection, or reported metric; their extraction was an aborted data-preparation step.
- Therefore, under Definition A-strict:
  - **Used Speakers (DEV):** 144 unique speakers.
  - **Untouched Speakers (TEST):** 356 unique speakers (out of 500 total).

### Sensitivity Definitions (Secondary Reporting Only)
The three alternative definitions are retained strictly as sensitivity checks:
1. **Definition A-reported:** Counts the 170-clip set plus the 48 extracted candidate clips (185 used speakers, 315 untouched speakers).
2. **Definition B:** Counts any clip read or processed by any script, including the 20 container hash-check clips (186 used speakers, 314 untouched speakers).
3. **Definition C:** Counts any clip listed in any candidate manifest, including the full 480-candidate stratified draw (410 used speakers, 90 untouched speakers).

---

## 2. Induced-Subgraph Partition & Feasibility

### A. Speaker-Level Induced Subgraph (Primary Partition)
- **TEST Pool:** Clips where **every** identified speaker (`source`, `target1`, `target2`, and path tokens) belongs to the 356 untouched speakers.
- **DEV Pool (Train/Val):** Clips where **every** identified speaker belongs to the 144 used speakers.
- **Dropped Clips:** Clips that span both pools (e.g. source from DEV, target from TEST) are dropped to guarantee zero identity leakage.
- **Surviving Counts (Definition A-strict):**
  - **Test Genuine Real Clips:** 356 clips (from 356 distinct speakers).
  - **Test Fake Clips:** 10,267 clips (from 356 distinct speakers).
  - **Feasibility Criterion ($\ge 300$ per class):** **SURVIVES** ($356 \ge 300$ real, $10,267 \ge 300$ fake).
- **Source-Video Token Overlap Check:**
  - YouTube 11-character video tokens in DEV: 167 unique IDs.
  - YouTube 11-character video tokens in TEST: 304 unique IDs.
  - Overlap across DEV and TEST: **0** (strictly disjoint).

### B. Component-Level Grouping (Clips Sharing Speaker OR Source Video)
- If the global identity graph is formed by linking clips that share a speaker **or** an 11-character source video token, the dataset condenses into exactly **10 connected components** (corresponding to the 10 demographic race $\times$ gender cells of 50 speakers each).
- Because the 170 transcoded clips were drawn from all 10 demographic cells, the 144 used speakers touch all 10 components.
- Consequently, an induced subgraph at the connected component level yields **0 surviving test clips**. Per Item 3 stop rule, this limitation is formally recorded.

---

## 3. Pre-Registered Metrics and Frozen Rules

1. **Labels:** Fixed pre-stated labels: $\text{Fake} = 1$, $\text{Real} = 0$.
2. **Operating Point:** Fixed threshold at $P(\text{Fake}) \ge 0.50$.
3. **Primary Metric:** Balanced accuracy on the locked speaker-disjoint test pool, with 2,000 speaker-cluster bootstrap resamples.
4. **Gates:**
   - **Gate A:** Balanced accuracy $\ge 0.90$ with 95% bootstrap CI lower bound $\ge 0.85$.
   - **Gate B:** Blocked. MegaFace removed. No generator set may be used or evaluated without prior written approval.
   - **Gate C:** $n = 0$, status "not tested". Option 2 removed.
5. **Representations & Weights:**
   - Audio: `facebook/wav2vec2-base` (Apache 2.0).
   - Visual: `resnet18` (PyTorch code BSD-3; weights carry ImageNet non-commercial research terms).
   - **No weights may be downloaded without explicit written approval.**
