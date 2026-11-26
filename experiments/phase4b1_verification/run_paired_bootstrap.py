"""
VeriSight AI – Phase 4B.1: Paired Statistical Comparison
Executes 5,000 paired bootstrap iterations across the three candidate models:
  1. Visual-Only Config C
  2. Interaction Stacking Meta-Learner
  3. Late Fusion Max Disjunction
Computes point estimates, delta (diff), standard errors, 95% bootstrap CIs, and p-values
for Accuracy, Recall, Specificity, F1-Score, and ROC-AUC.
Generates:
  - experiments/phase4b1_verification/paired_bootstrap_comparison.csv
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path("C:/deepfake-detector")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

EXP4B_DIR = PROJECT_ROOT / "experiments" / "phase4b_fusion"
EXP4B1_DIR = PROJECT_ROOT / "experiments" / "phase4b1_verification"
TEST_PRED_CSV = EXP4B_DIR / "final_test_predictions.csv"
DEV_OOF_CSV = EXP4B_DIR / "oof_predictions.csv"
OUT_CSV = EXP4B1_DIR / "paired_bootstrap_comparison.csv"

def compute_metrics_vector(y_true, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    acc = accuracy_score(y_true, preds)
    rec = recall_score(y_true, preds, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, preds, zero_division=0)
    try:
        auc = roc_auc_score(y_true, probs)
    except Exception:
        auc = 0.5
    return {
        "acc": acc,
        "rec": rec,
        "spec": spec,
        "f1": f1,
        "auc": auc
    }

def run_paired_bootstrap(y_true, probs_a, probs_b, name_a, name_b, n_bootstraps=5000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)

    # Point estimates on full cohort
    m_a_full = compute_metrics_vector(y_true, probs_a)
    m_b_full = compute_metrics_vector(y_true, probs_b)

    deltas = {
        "acc": [],
        "rec": [],
        "spec": [],
        "f1": [],
        "auc": []
    }

    for _ in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        
        m_a = compute_metrics_vector(y_b, probs_a[idx])
        m_b = compute_metrics_vector(y_b, probs_b[idx])

        for k in deltas.keys():
            deltas[k].append(m_a[k] - m_b[k])

    results = []
    metric_names = [
        ("Accuracy", "acc"),
        ("Wav2Lip Recall", "rec"),
        ("Authentic Specificity", "spec"),
        ("F1-Score", "f1"),
        ("ROC-AUC", "auc")
    ]

    for display_name, k in metric_names:
        pt_a = m_a_full[k]
        pt_b = m_b_full[k]
        pt_delta = pt_a - pt_b
        
        arr = np.array(deltas[k])
        se = float(np.std(arr))
        ci_lo = float(np.percentile(arr, 2.5))
        ci_hi = float(np.percentile(arr, 97.5))
        
        # Two-sided empirical p-value for null hypothesis delta = 0
        p_val = 2.0 * min(np.mean(arr >= 0), np.mean(arr <= 0))
        p_val = min(1.0, max(1.0 / n_bootstraps, p_val))

        is_sig = (ci_lo > 0 and ci_hi > 0) or (ci_lo < 0 and ci_hi < 0)

        results.append({
            "Comparison": f"{name_a} vs {name_b}",
            "Model_A": name_a,
            "Model_B": name_b,
            "Metric": display_name,
            "Model_A_Estimate": round(pt_a, 4),
            "Model_B_Estimate": round(pt_b, 4),
            "Delta (A - B)": round(pt_delta, 4),
            "Delta_SE": round(se, 4),
            "95% CI Lower": round(ci_lo, 4),
            "95% CI Upper": round(ci_hi, 4),
            "Empirical p-value": round(p_val, 4),
            "Statistically Significant": is_sig
        })

    return results

def main():
    print("=" * 80)
    print("VeriSight AI – Phase 4B.1: Paired Bootstrap Statistical Comparison")
    print("=" * 80)

    # 1. Load test predictions (N=300)
    test_df = pd.read_csv(TEST_PRED_CSV)
    y_test = test_df["target_class"].values

    p_vis = test_df["prob_vis"].values
    p_stack = test_df["prob_fused"].values
    p_max = test_df["prob_late_max"].values

    print(f"Loaded {len(test_df)} test samples from {TEST_PRED_CSV}")
    print(f"Class counts: {sum(y_test==0)} Authentic, {sum(y_test==1)} Wav2Lip Manipulated")

    all_comparisons = []

    # Comparison 1: Visual-only Config C vs Interaction Stacking
    print("\nRunning Bootstrap: Visual-Only vs Interaction Stacking...")
    c1 = run_paired_bootstrap(y_test, p_vis, p_stack, "Visual Config C", "Interaction Stacking")
    all_comparisons.extend(c1)

    # Comparison 2: Visual-only Config C vs Late Fusion Max Disjunction
    print("Running Bootstrap: Visual-Only vs Max Disjunction...")
    c2 = run_paired_bootstrap(y_test, p_vis, p_max, "Visual Config C", "Max Disjunction")
    all_comparisons.extend(c2)

    # Comparison 3: Interaction Stacking vs Late Fusion Max Disjunction
    print("Running Bootstrap: Interaction Stacking vs Max Disjunction...")
    c3 = run_paired_bootstrap(y_test, p_stack, p_max, "Interaction Stacking", "Max Disjunction")
    all_comparisons.extend(c3)

    res_df = pd.DataFrame(all_comparisons)
    res_df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved paired bootstrap comparison results to: {OUT_CSV}")

    print("\n--- Summary of Paired Statistical Comparisons (5,000 Iterations) ---")
    print(res_df[["Comparison", "Metric", "Model_A_Estimate", "Model_B_Estimate", "Delta (A - B)", "95% CI Lower", "95% CI Upper", "Empirical p-value", "Statistically Significant"]].to_string(index=False))

if __name__ == "__main__":
    main()
