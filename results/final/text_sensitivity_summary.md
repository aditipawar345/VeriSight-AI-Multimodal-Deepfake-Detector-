# Text Channel Sensitivity Analysis Summary

**Date:** 2026-11-14  
**Clips Evaluated (n):** 170 (FakeAVCeleb, CelebV-HQ, TalkingHeadBench)  
**Clusters (Union Grouping):** 146  
**Cross-Validation:** 5-fold StratifiedGroupKFold across 20 random seeds (42 to 61)  
**Evaluator:** RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=seed)  
**Operating Point:** Fixed threshold at 0.50 (no threshold search)  

---

## 1. Feature Conditions
- **Condition A (All 48 Features):** 32 audio (`aud_`), 8 visual (`vid_`), 8 text (`txt_`)
- **Condition B (Audio + Visual Only):** 32 audio (`aud_`), 8 visual (`vid_`), 0 text

---

## 2. Performance Comparison (Mean +/- SD across 20 seeds)

| Metric | Condition A (All 48) | Condition B (Aud + Vid Only) | Paired Difference (A - B) | 95% Cluster-Bootstrap CI (2,000 resamples) |
|---|---|---|---|---|
| **ROC AUC** | 0.7486 +/- 0.0228 | 0.7472 +/- 0.0222 | +0.0014 +/- 0.0133 | [-0.0120, +0.0144] |
| **Balanced Accuracy (0.50)** | 0.6779 +/- 0.0232 | 0.6771 +/- 0.0255 | +0.0009 +/- 0.0262 | [-0.0164, +0.0190] |

---

## 3. Pre-Registered Decision Rule
- "contributes" if AUC-difference CI lies entirely above zero
- "reduces" if AUC-difference CI lies entirely below zero
- otherwise "no detectable contribution"

**Finding:** The 95% cluster-bootstrap CI for AUC difference is **[-0.0120, +0.0144]**, which spans zero.  
**Decision:** **no detectable contribution**

*Note: The deployed model and decision policy remain unchanged.*
