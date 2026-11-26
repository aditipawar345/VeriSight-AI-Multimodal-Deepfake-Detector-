# Metrics & Confidence Interval Report (Phase 4A.2)

## 1. Complete Metric Table with Exact Sample Fractions

| Metric | Point Estimate | Exact Sample Fraction | 95% Confidence Interval | Interval Half-Width | Estimation Methodology |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Accuracy** | **64.33%** | **193 / 300** | **[58.76%, 69.54%]** | $\pm 5.39\%$ | Wilson Score Interval ($N=300$) |
| **Balanced Accuracy** | **64.33%** | **$\frac{1}{2}(\frac{94}{150} + \frac{99}{150})$** | **[58.76%, 69.54%]** | $\pm 5.39\%$ | Macro-average of recall & specificity |
| **Recall (Wav2Lip Detection)** | **62.67%** | **94 / 150** | **[54.70%, 70.00%]** | $\pm 7.65\%$ | Wilson Score Interval ($n_1=150$) |
| **Specificity (Authentic Retention)** | **66.00%** | **99 / 150** | **[58.10%, 73.10%]** | $\pm 7.50\%$ | Wilson Score Interval ($n_0=150$) |
| **Precision** | **64.83%** | **94 / 145** | **[56.76%, 72.13%]** | $\pm 7.68\%$ | Wilson Score Interval ($n=145$) |
| **False Positive Rate (FPR)** | **34.00%** | **51 / 150** | **[26.90%, 41.90%]** | $\pm 7.50\%$ | Wilson Score Interval ($n_0=150$) |
| **False Negative Rate (FNR)** | **37.33%** | **56 / 150** | **[30.00%, 45.30%]** | $\pm 7.65\%$ | Wilson Score Interval ($n_1=150$) |
| **F1-Score** | **63.73%** | Harmonic Mean | — | — | $2 \cdot \frac{\text{Prec} \cdot \text{Rec}}{\text{Prec} + \text{Rec}}$ |
| **ROC-AUC** | **0.7258** | Continuous Ranking | **[0.6700, 0.7791]** | $\pm 0.0546$ | 1,000-Iteration Bootstrap Percentile |
| **Brier Calibration Score** | **0.2129** | Mean Squared Error | — | — | Mean squared probability error |

## 2. Confusion Matrix Summary
```
                            Predicted Authentic (0)     Predicted Manipulated (1)     Total
True Authentic (0)                TN = 99 (66.0%)             FP = 51 (34.0%)          150
True Manipulated (1)              FN = 56 (37.3%)             TP = 94 (62.7%)          150
Total Predicted                         155                         145                300
```
