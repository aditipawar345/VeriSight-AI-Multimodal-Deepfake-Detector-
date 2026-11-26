# Updated Statistical Verification & 5,000-Iteration Bootstrap Report (Phase 4A.3)

## 1. Methodology & Speaker-Cluster Resampling Justification
- **Evaluation Dataset Size:** $N = 300$ clips (150 Authentic `RealVideo-RealAudio`, 150 Manipulated `FakeVideo-RealAudio` Wav2Lip).
- **Cluster Structure:** In the independent evaluation cohort, every single clip corresponds to a **unique celebrity identity (300 distinct identities)**. Consequently, each cluster has size $M_i = 1$. Under this condition, cluster-level bootstrap is mathematically identical to sample-level stratified bootstrap.
- **Stratified Resampling Protocol:**
  - Resampling with replacement within the Authentic ($n_0=150$) and Manipulated ($n_1=150$) classes separately.
  - Total Iterations: **5,000 independent resamples**.
  - Random Seed: **`42`** (reproducible NumPy Generator).

---

## 2. Updated 95% Confidence Interval Table (5,000 Iterations)

| Metric | Point Estimate | Exact Sample Fraction | Bootstrap Mean | 95% Bootstrap CI (Percentile) | Margin of Error ($\pm$) | Standard Error ($SE$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Accuracy** | **64.33%** | **193 / 300** | **64.32%** | **[58.67%, 69.67%]** | $\pm 5.50\%$ | 2.75% |
| **Balanced Accuracy** | **64.33%** | $\frac{1}{2}(\frac{94}{150} + \frac{99}{150})$ | **64.32%** | **[58.67%, 69.67%]** | $\pm 5.50\%$ | 2.75% |
| **Recall (Wav2Lip Detection)** | **62.67%** | **94 / 150** | **62.58%** | **[54.67%, 70.67%]** | $\pm 8.00\%$ | 3.96% |
| **Specificity (Authentic)** | **66.00%** | **99 / 150** | **66.06%** | **[58.67%, 73.33%]** | $\pm 7.33\%$ | 3.90% |
| **Precision** | **64.83%** | **94 / 145** | **64.89%** | **[58.99%, 70.92%]** | $\pm 5.96\%$ | 2.98% |
| **F1-Score** | **63.73%** | Harmonic Mean | **63.66%** | **[57.63%, 69.48%]** | $\pm 5.93\%$ | 3.01% |
| **ROC-AUC** | **0.7258** | Continuous Ranking | **0.7259** | **[0.6672, 0.7800]** | $\pm 0.0564$ | 0.0286 |
| **Brier Score** | **0.2129** | Probability Error | **0.2129** | **[0.1989, 0.2278]** | $\pm 0.0145$ | 0.0074 |

---

## 3. Internal Consistency Verification Checklist
- [x] Total confusion matrix elements: $TN + FP + FN + TP = 99 + 51 + 56 + 94 = 300$
- [x] Actual ground-truth real count: $TN + FP = 99 + 51 = 150$
- [x] Actual ground-truth fake count: $TP + FN = 94 + 56 = 150$
- [x] Positive prediction rate: $rac{TP + FP}{N} = rac{94 + 51}{300} = rac{145}{300} = 48.33\%$
- [x] Negative prediction rate: $rac{TN + FN}{N} = rac{99 + 56}{300} = rac{155}{300} = 51.67\%$
- [x] False Positive Rate: $FPR = 1 - \text{Specificity} = 1 - 0.6600 = 0.3400$ ($34.00\%$)
- [x] False Negative Rate: $FNR = 1 - \text{Recall} = 1 - 0.6267 = 0.3733$ ($37.33\%$)
