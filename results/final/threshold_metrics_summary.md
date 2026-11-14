# Threshold Metrics Summary (Frozen Model at Threshold 0.50)

**Evaluation note:** All metrics represent: *out-of-fold estimate for the frozen model's behaviour on unseen speakers*.  
**Dataset:** 170 clips across 146 union clusters  
**Cross-Validation:** 5-fold StratifiedGroupKFold across 20 random seeds (42 to 61)  
**Estimator:** RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=seed)  
**Decision Threshold:** Frozen at 0.50 (no threshold search)  

---

## Performance Summary Table

| Metric | Median across 20 seeds | Range across 20 seeds [Min, Max] | Seed 42 Value | Seed 42 95% Cluster-Bootstrap CI (2,000 resamples) |
|---|---|---|---|---|
| **Recall on Fakes (TPR)** | 67.06% | [57.65%, 70.59%] | 70.59% | [60.53%, 80.44%] |
| **False-Positive Rate on Reals (FPR)** | 30.00% | [24.71%, 35.29%] | 30.59% | [20.93%, 40.79%] |
| **Balanced Accuracy** | 68.24% | [62.35%, 71.76%] | 70.00% | [63.08%, 76.61%] |

All rows are documented with status **Provisional** in the presentation claims ledger.
