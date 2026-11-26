# Phase 4A.2: Statistical Confidence Interval Report

## Sample Size Overview
- **Total Independent Evaluation Clips:** $N = 300$
- **Authentic Talking-Head Clips:** $n_0 = 150$
- **Wav2Lip Manipulated Clips:** $n_1 = 150$
- **Speaker Independence:** 100% speaker-disjoint (300 distinct celebrity identities, 0 overlap with training).

## 95% Confidence Intervals (Wilson Score & Bootstrap)

| Metric | Point Estimate | 95% Confidence Interval (Lower - Upper) | Margin of Error | Methodology |
| :--- | :---: | :---: | :---: | :--- |
| **Accuracy** | **64.33%** | **[58.76%, 69.54%]** | $\pm 5.39\%$ | Wilson Score Interval ($N=300$) |
| **Recall (Wav2Lip Detection)** | **62.67%** | **[54.70%, 70.00%]** | $\pm 7.65\%$ | Wilson Score Interval ($n_1=150$) |
| **Specificity (Authentic)** | **66.00%** | **[58.10%, 73.10%]** | $\pm 7.50\%$ | Wilson Score Interval ($n_0=150$) |
| **Precision** | **64.83%** | **[56.76%, 72.13%]** | $\pm 7.68\%$ | Wilson Score Interval ($k=94, n=145$) |
| **False Positive Rate (FPR)** | **34.00%** | **[26.90%, 41.90%]** | $\pm 7.50\%$ | Wilson Score Interval ($n_0=150$) |
| **False Negative Rate (FNR)** | **37.33%** | **[30.00%, 45.30%]** | $\pm 7.65\%$ | Wilson Score Interval ($n_1=150$) |
| **ROC-AUC** | **0.7258** | **[0.6700, 0.7791]** | $\pm 0.0546$ | 1,000-Iteration Bootstrap Percentile |

### Contrast with Phase 4A Small-Sample Uncertainty
- In Phase 4A ($N=20$ Wav2Lip clips), a single sample swung accuracy by $\pm 5.0\%$, yielding a wide 95% CI of $[53.1\%, 88.8\%]$ ($\pm 17.8\%$).
- In Phase 4A.2 ($N=150$ Wav2Lip clips), each sample represents only $0.67\%$, tightening the 95% CI margin of error down to **$\pm 7.65\%$**.
