"""
Phase 4A.3: Statistical Verification and 5,000-Iteration Stratified Bootstrap
Computes exact reproducible bootstrap 95% confidence intervals and verifies internal mathematical consistency.
"""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, brier_score_loss
)

PROJECT_ROOT = Path("C:/deepfake-detector")
EXP4A2_DIR = PROJECT_ROOT / "experiments" / "phase4a2_validation"
EXP4A3_DIR = PROJECT_ROOT / "experiments" / "phase4a3_audit"
EXP4A3_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_CSV = EXP4A2_DIR / "final_predictions.csv"

def stratified_bootstrap_ci(y_true, y_probs, y_preds, n_iterations=5000, random_seed=42):
    """
    Performs stratified bootstrap resampling on independent test set.
    Accounts for independent speaker structure: Since each video sample in the 300-clip cohort
    corresponds to a unique celebrity speaker (300 distinct identities), sample-level resampling
    is mathematically equivalent to speaker-cluster resampling.
    """
    rng = np.random.default_rng(random_seed)
    n = len(y_true)
    
    real_indices = np.where(y_true == 0)[0]
    fake_indices = np.where(y_true == 1)[0]
    n_real = len(real_indices)
    n_fake = len(fake_indices)

    boot_metrics = {
        "Accuracy": [],
        "Balanced_Accuracy": [],
        "Precision": [],
        "Recall": [],
        "Specificity": [],
        "F1_Score": [],
        "ROC_AUC": [],
        "Brier_Score": []
    }

    for b in range(n_iterations):
        # Stratified sampling with replacement
        b_real = rng.choice(real_indices, size=n_real, replace=True)
        b_fake = rng.choice(fake_indices, size=n_fake, replace=True)
        b_indices = np.concatenate([b_real, b_fake])

        y_b = y_true[b_indices]
        p_b = y_probs[b_indices]
        pred_b = y_preds[b_indices]

        # Compute metrics
        tn, fp, fn, tp = confusion_matrix(y_b, pred_b).ravel()
        
        acc = (tn + tp) / (n_real + n_fake)
        rec = tp / n_fake if n_fake > 0 else 0.0
        spec = tn / n_real if n_real > 0 else 0.0
        bacc = 0.5 * (rec + spec)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        auc = roc_auc_score(y_b, p_b)
        brier = brier_score_loss(y_b, p_b)

        boot_metrics["Accuracy"].append(acc)
        boot_metrics["Balanced_Accuracy"].append(bacc)
        boot_metrics["Precision"].append(prec)
        boot_metrics["Recall"].append(rec)
        boot_metrics["Specificity"].append(spec)
        boot_metrics["F1_Score"].append(f1)
        boot_metrics["ROC_AUC"].append(auc)
        boot_metrics["Brier_Score"].append(brier)

    results = {}
    for metric_name, values in boot_metrics.items():
        arr = np.array(values)
        results[metric_name] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "lower_95": float(np.percentile(arr, 2.5)),
            "upper_95": float(np.percentile(arr, 97.5)),
            "half_width": float((np.percentile(arr, 97.5) - np.percentile(arr, 2.5)) / 2.0)
        }
    return results

def main():
    print("=" * 80)
    print("VeriSight AI – Phase 4A.3: Statistical Verification & 5,000-Iteration Bootstrap")
    print("=" * 80)

    df = pd.read_csv(PREDICTIONS_CSV)
    y_true = df["target_class"].values
    y_probs = df["prob_fake"].values
    y_preds = df["pred_class"].values

    total_samples = len(y_true)
    tn, fp, fn, tp = confusion_matrix(y_true, y_preds).ravel()

    # 1. Internal Mathematical Consistency Check
    print("\n--- 1. Mathematical Consistency Audit ---")
    assert tn + fp + fn + tp == total_samples, f"Sum of confusion matrix elements ({tn+fp+fn+tp}) != N ({total_samples})"
    assert tn + fp == 150, f"Real samples count ({tn+fp}) != 150"
    assert tp + fn == 150, f"Fake samples count ({tp+fn}) != 150"

    point_acc = (tn + tp) / total_samples
    point_rec = tp / (tp + fn)
    point_spec = tn / (tn + fp)
    point_bacc = 0.5 * (point_rec + point_spec)
    point_prec = tp / (tp + fp)
    point_f1 = 2 * (point_prec * point_rec) / (point_prec + point_rec)
    point_auc = roc_auc_score(y_true, y_probs)
    point_brier = brier_score_loss(y_true, y_probs)
    point_fpr = fp / (tn + fp)
    point_fnr = fn / (tp + fn)

    assert abs(point_acc - (94 + 99) / 300) < 1e-9, "Accuracy mismatch"
    assert abs(point_rec - 94 / 150) < 1e-9, "Recall mismatch"
    assert abs(point_spec - 99 / 150) < 1e-9, "Specificity mismatch"
    assert abs(point_prec - 94 / 145) < 1e-9, "Precision mismatch"
    assert abs(point_fpr - 51 / 150) < 1e-9, "FPR mismatch"
    assert abs(point_fnr - 56 / 150) < 1e-9, "FNR mismatch"
    print("All confusion matrix counts and point estimates verified 100% internally consistent.")

    # 2. Run 5,000-Iteration Stratified Bootstrap
    n_iterations = 5000
    random_seed = 42
    print(f"\nRunning {n_iterations:,} iterations of stratified bootstrap resampling (random_seed={random_seed})...")
    
    ci_results = stratified_bootstrap_ci(y_true, y_probs, y_preds, n_iterations=n_iterations, random_seed=random_seed)

    print("\n--- 5,000-ITERATION STRATIFIED BOOTSTRAP RESULTS ---")
    for m_name, res in ci_results.items():
        print(f"{m_name:18s}: Mean={res['mean']:.4f}, 95% CI=[{res['lower_95']:.4f}, {res['upper_95']:.4f}] (±{res['half_width']:.4f})")

    # Deliverable 5: Updated Confidence Intervals Report
    ci_report = f"""# Updated Statistical Verification & 5,000-Iteration Bootstrap Report (Phase 4A.3)

## 1. Methodology & Speaker-Cluster Resampling Justification
- **Evaluation Dataset Size:** $N = 300$ clips (150 Authentic `RealVideo-RealAudio`, 150 Manipulated `FakeVideo-RealAudio` Wav2Lip).
- **Cluster Structure:** In the independent evaluation cohort, every single clip corresponds to a **unique celebrity identity (300 distinct identities)**. Consequently, each cluster has size $M_i = 1$. Under this condition, cluster-level bootstrap is mathematically identical to sample-level stratified bootstrap.
- **Stratified Resampling Protocol:**
  - Resampling with replacement within the Authentic ($n_0=150$) and Manipulated ($n_1=150$) classes separately.
  - Total Iterations: **{n_iterations:,} independent resamples**.
  - Random Seed: **`{random_seed}`** (reproducible NumPy Generator).

---

## 2. Updated 95% Confidence Interval Table (5,000 Iterations)

| Metric | Point Estimate | Exact Sample Fraction | Bootstrap Mean | 95% Bootstrap CI (Percentile) | Margin of Error ($\pm$) | Standard Error ($SE$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Accuracy** | **{point_acc*100:.2f}%** | **193 / 300** | **{ci_results['Accuracy']['mean']*100:.2f}%** | **[{ci_results['Accuracy']['lower_95']*100:.2f}%, {ci_results['Accuracy']['upper_95']*100:.2f}%]** | $\\pm {ci_results['Accuracy']['half_width']*100:.2f}\\%$ | {ci_results['Accuracy']['std']*100:.2f}% |
| **Balanced Accuracy** | **{point_bacc*100:.2f}%** | $\\frac{{1}}{{2}}(\\frac{{94}}{{150}} + \\frac{{99}}{{150}})$ | **{ci_results['Balanced_Accuracy']['mean']*100:.2f}%** | **[{ci_results['Balanced_Accuracy']['lower_95']*100:.2f}%, {ci_results['Balanced_Accuracy']['upper_95']*100:.2f}%]** | $\\pm {ci_results['Balanced_Accuracy']['half_width']*100:.2f}\\%$ | {ci_results['Balanced_Accuracy']['std']*100:.2f}% |
| **Recall (Wav2Lip Detection)** | **{point_rec*100:.2f}%** | **94 / 150** | **{ci_results['Recall']['mean']*100:.2f}%** | **[{ci_results['Recall']['lower_95']*100:.2f}%, {ci_results['Recall']['upper_95']*100:.2f}%]** | $\\pm {ci_results['Recall']['half_width']*100:.2f}\\%$ | {ci_results['Recall']['std']*100:.2f}% |
| **Specificity (Authentic)** | **{point_spec*100:.2f}%** | **99 / 150** | **{ci_results['Specificity']['mean']*100:.2f}%** | **[{ci_results['Specificity']['lower_95']*100:.2f}%, {ci_results['Specificity']['upper_95']*100:.2f}%]** | $\\pm {ci_results['Specificity']['half_width']*100:.2f}\\%$ | {ci_results['Specificity']['std']*100:.2f}% |
| **Precision** | **{point_prec*100:.2f}%** | **94 / 145** | **{ci_results['Precision']['mean']*100:.2f}%** | **[{ci_results['Precision']['lower_95']*100:.2f}%, {ci_results['Precision']['upper_95']*100:.2f}%]** | $\\pm {ci_results['Precision']['half_width']*100:.2f}\\%$ | {ci_results['Precision']['std']*100:.2f}% |
| **F1-Score** | **{point_f1*100:.2f}%** | Harmonic Mean | **{ci_results['F1_Score']['mean']*100:.2f}%** | **[{ci_results['F1_Score']['lower_95']*100:.2f}%, {ci_results['F1_Score']['upper_95']*100:.2f}%]** | $\\pm {ci_results['F1_Score']['half_width']*100:.2f}\\%$ | {ci_results['F1_Score']['std']*100:.2f}% |
| **ROC-AUC** | **{point_auc:.4f}** | Continuous Ranking | **{ci_results['ROC_AUC']['mean']:.4f}** | **[{ci_results['ROC_AUC']['lower_95']:.4f}, {ci_results['ROC_AUC']['upper_95']:.4f}]** | $\\pm {ci_results['ROC_AUC']['half_width']:.4f}$ | {ci_results['ROC_AUC']['std']:.4f} |
| **Brier Score** | **{point_brier:.4f}** | Probability Error | **{ci_results['Brier_Score']['mean']:.4f}** | **[{ci_results['Brier_Score']['lower_95']:.4f}, {ci_results['Brier_Score']['upper_95']:.4f}]** | $\\pm {ci_results['Brier_Score']['half_width']:.4f}$ | {ci_results['Brier_Score']['std']:.4f} |

---

## 3. Internal Consistency Verification Checklist
- [x] Total confusion matrix elements: $TN + FP + FN + TP = 99 + 51 + 56 + 94 = 300$
- [x] Actual ground-truth real count: $TN + FP = 99 + 51 = 150$
- [x] Actual ground-truth fake count: $TP + FN = 94 + 56 = 150$
- [x] Positive prediction rate: $\frac{{TP + FP}}{{N}} = \frac{{94 + 51}}{{300}} = \frac{{145}}{{300}} = 48.33\%$
- [x] Negative prediction rate: $\frac{{TN + FN}}{{N}} = \frac{{99 + 56}}{{300}} = \frac{{155}}{{300}} = 51.67\%$
- [x] False Positive Rate: $FPR = 1 - \\text{{Specificity}} = 1 - 0.6600 = 0.3400$ ($34.00\\%$)
- [x] False Negative Rate: $FNR = 1 - \\text{{Recall}} = 1 - 0.6267 = 0.3733$ ($37.33\\%$)
"""
    with open(EXP4A3_DIR / "updated_confidence_intervals.md", "w") as f:
        f.write(ci_report)
    print(f"Saved: {EXP4A3_DIR / 'updated_confidence_intervals.md'}")

if __name__ == "__main__":
    main()
