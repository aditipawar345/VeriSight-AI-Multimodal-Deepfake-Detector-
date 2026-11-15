# Figures Built From Saved Outputs

This directory contains five figures generated strictly from existing, saved evaluation outputs without new computation. All figures use a plain style readable at slide dimensions, with labeled axes and units, and include footers specifying source filenames and their SHA-256 hashes.

The drawing script is [`make_figures.py`](make_figures.py).

---

## 1. Figure Inventory

### 1. `auc_seeds.png`
- **Description:** ROC AUC for union-grouped cross-validation (146 clusters) and random 5-fold cross-validation across seeds 42 to 61 (20 seeds), plotted as box plots with jittered point strips.
- **Numbers Shown:**
  - Grouped CV: Median = 0.7567, Mean = 0.7486 (CLM-002), Range = [0.6827, 0.7799]
  - Random CV: Median = 0.7599, Mean = 0.7607, Range = [0.7228, 0.7846]
- **Sources:**
  - `results/phase8/cv_20seeds_grouped.csv` (SHA-256: `dfa32152e32a46da0e2fb6179d9dfebbc9505b9e60ce42db9bcd291dd1cc73a5`)
  - `results/phase8/cv_20seeds_random.csv` (SHA-256: `296dd5954e23d379c262bdbb262113ed6752a89ec3f4a9d187529b501e0f159c`)
- **Generated File SHA-256:** `7fc50ceb3371ee2b52af5ebe60e448e2e5c59def6c7d64ba30e847b3fef3a0ac`

---

### 2. `triage_by_type.png`
- **Description:** Median share of fakes caught in the top 30% triage queue across 20 union-grouped seeds for voice-clone (audio fake), face-swap (video fake), and modern fakes (TalkingHeadBench), with range error bars and a dashed red line at 30% labeled "random review (30% queue budget)".
- **Numbers Shown:**
  - Voice-Clone (Audio Fake, n=40): Median = 75.0%, Range = [65.0%, 82.5%]
  - Face-Swap (Video Fake, n=20): Median = 15.0%, Range = [5.0%, 25.0%]
  - Modern Fakes (TalkingHeadBench, n=25): Median = 28.0%, Range = [20.0%, 40.0%]
  - Baseline reference: 30.0%
- **Source:**
  - `results/phase8/cv_20seeds_grouped.csv` (SHA-256: `dfa32152e32a46da0e2fb6179d9dfebbc9505b9e60ce42db9bcd291dd1cc73a5`)
- **Generated File SHA-256:** `c8cb22fa11e740a1afbffc985e11b8a8ef046086e483a93f532c70c2a3395691`

---

### 3. `ppv_base_rate.png`
- **Description:** Positive predictive value (precision in reviewed queue) across hypothetical prevalence base rates (1%, 5%, and 20%) calculated deterministically from the operating point in the claims ledger (top 30% queue, Sensitivity = 0.4588, FPR = 0.1412). Labeled as point estimates.
- **Numbers Shown:**
  - Prevalence 1%: PPV = 3.18% (point estimate)
  - Prevalence 5%: PPV = 14.61% (point estimate, matches CLM-009)
  - Prevalence 20%: PPV = 44.83% (point estimate)
- **Source:**
  - `results/phase8/claims_ledger.csv` (Claims CLM-004, CLM-009, SHA-256: `870e433cd1e24a0bc958ade4c0504e4bb9e5a6b21aa7d007be59a4fb01cbcf1c`)
- **Generated File SHA-256:** `d8aeb9d3534f706b15b2ddfd4a02fbe007da5c9d9ec98d0eef758c7c58aa89fe`

---

### 4. `modern_zero_shot.png`
- **Description:** Zero-shot modern fake ROC AUC point estimates and 95% bootstrap confidence intervals for both evaluation designs (models trained without TalkingHeadBench samples, evaluated against held-out reals). Features chance reference at AUC = 0.50 and prominent banner "not demonstrated: no detectable ranking".
- **Numbers Shown:**
  - 12/13 Design (CLM-015, n=37): AUC = 0.4824, 95% Bootstrap CI: [0.2953, 0.6795]
  - 5-Fold Design (CLM-016, n=49): AUC = 0.4558, 95% Bootstrap CI: [0.2964, 0.6233]
  - Reference chance level: 0.5000
- **Source:**
  - `results/phase8/claims_ledger.csv` (Claims CLM-015, CLM-016, SHA-256: `870e433cd1e24a0bc958ade4c0504e4bb9e5a6b21aa7d007be59a4fb01cbcf1c`)
- **Generated File SHA-256:** `0e1738bac178a00878f836d81678f9bda48bed83d19c723c1e178144713059c6`

---

### 5. `measurement.png`
- **Description:** Status graphic for purpose-recorded real footage false-positive rate measurement. Since `results/measurement/summary.md` was not generated (ethics approval confirmation was absent in the session), the figure displays "Measurement not run".
- **Numbers Shown:** None (text status display).
- **Source:**
  - `results/measurement/summary.md` (File absent — ethics approval prerequisite not met)
- **Generated File SHA-256:** `adda847f5aa7b7e3b56bf8493071afece9222cab24a8c5152020bbb7db86409f`

---

## 2. Reproduction
To regenerate all figures:
```cmd
venv\Scripts\python results\final\figures\make_figures.py
```
