"""
VeriSight AI – Phase 4B: Model Freezing and Final Independent Test Evaluation
Step 1: Fit and freeze the selected fusion meta-learner (Interaction Stacking Meta-Learner)
Step 2: Evaluate ONCE on the sealed 300-clip Phase 4A.2 test cohort
Step 3: Generate confusion_matrix.png and roc_curve.png
Step 4: Save final_test_predictions.csv and output comprehensive test metrics.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path("C:/deepfake-detector")
sys.path.insert(0, str(PROJECT_ROOT))

import math
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve, brier_score_loss
)

EXP_DIR = PROJECT_ROOT / "experiments" / "phase4b_fusion"
DEV_OOF_CSV = EXP_DIR / "oof_predictions.csv"
TEST_VIS_CSV = PROJECT_ROOT / "experiments" / "phase4a2_validation" / "independent_predictions.csv"
TEST_AUD_CSV = PROJECT_ROOT / "experiments" / "phase4a3_audit" / "audio_only_predictions.csv"
FROZEN_MODEL_PATH = EXP_DIR / "selected_fusion_model.joblib"
FINAL_TEST_PRED_CSV = EXP_DIR / "final_test_predictions.csv"

def wilson_score_interval(k, n, confidence=0.95):
    """Computes exact Wilson score confidence interval for a binomial proportion k/n."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z = 1.95996
    denom = 1.0 + (z**2) / n
    centre = (p + (z**2) / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1 - p) / n) + ((z**2) / (4 * (n**2))))) / denom
    lower = max(0.0, centre - margin)
    upper = min(1.0, centre + margin)
    return p, lower, upper

def bootstrap_roc_auc_ci(y_true, y_probs, n_bootstraps=5000, random_seed=42):
    """Computes bootstrap 95% confidence interval for ROC-AUC."""
    rng = np.random.default_rng(random_seed)
    boot_aucs = []
    n = len(y_true)
    for _ in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        auc = roc_auc_score(y_true[idx], y_probs[idx])
        boot_aucs.append(auc)
    lower = float(np.percentile(boot_aucs, 2.5))
    upper = float(np.percentile(boot_aucs, 97.5))
    return lower, upper

def compute_ece(y_true, y_prob, n_bins=5):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i+1])
        else:
            mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i+1])
        n_b = np.sum(mask)
        if n_b > 0:
            obs = np.mean(y_true[mask])
            pred = np.mean(y_prob[mask])
            ece += (n_b / len(y_true)) * abs(obs - pred)
    return ece

def build_meta_features(pv, pa):
    """Constructs 5 interaction meta-features from visual and audio probabilities."""
    return np.column_stack([
        pv,
        pa,
        pv * pa,
        np.abs(pv - pa),
        np.maximum(pv, pa)
    ])

def main():
    print("=" * 80)
    print("VeriSight AI – Phase 4B: Model Freezing and Final Independent Evaluation")
    print("=" * 80)

    # 1. Fit and freeze selected fusion model on Development OOF
    oof_df = pd.read_csv(DEV_OOF_CSV)
    y_dev = oof_df["y_true"].values
    p_vis_dev = oof_df["prob_vis"].values
    p_aud_dev = oof_df["prob_aud"].values

    X_meta_dev = build_meta_features(p_vis_dev, p_aud_dev)

    # Selected Model: Regularized Logistic Regression on Interaction Meta-Features
    print("Fitting Interaction Stacking Meta-Learner on development OOF representations...")
    meta_model = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", random_state=42)
    meta_model.fit(X_meta_dev, y_dev)

    fusion_checkpoint = {
        "architecture_name": "Interaction Stacking Meta-Learner (F3)",
        "meta_model": meta_model,
        "feature_names": ["p_vis", "p_aud", "p_vis_x_aud", "abs_diff", "max_prob"],
        "hyperparameters": {"C": 1.0, "penalty": "l2", "solver": "lbfgs", "random_state": 42},
        "decision_threshold": 0.50,
        "training_set": "170 transcoded clips (GroupKFold 5-fold OOF predictions)",
        "coefficients": meta_model.coef_[0].tolist(),
        "intercept": float(meta_model.intercept_[0]),
        "fallback_policy": "Dynamic routing to unimodal branch when any modality is unavailable"
    }

    joblib.dump(fusion_checkpoint, FROZEN_MODEL_PATH)
    print(f"Frozen fusion checkpoint saved to: {FROZEN_MODEL_PATH}")
    print(f"Meta-Learner Coefficients: {meta_model.coef_[0]} | Intercept: {meta_model.intercept_[0]:.4f}")

    # 2. Load Sealed Independent Test Set
    test_vis_df = pd.read_csv(TEST_VIS_CSV)
    test_aud_df = pd.read_csv(TEST_AUD_CSV)

    # Align by clip_id
    test_merged = pd.merge(test_vis_df, test_aud_df[["clip_id", "prob_audio_fake", "pred_audio_class", "correct_audio"]], on="clip_id")
    if len(test_merged) != 300:
        raise ValueError(f"Expected 300 test clips, found {len(test_merged)}")

    y_test = test_merged["target_class"].values
    p_vis_test = test_merged["prob_fake"].values
    p_aud_test = test_merged["prob_audio_fake"].values

    print(f"\nSealed Independent Test Set Loaded: {len(test_merged)} clips")
    print(f"Class breakdown: {sum(y_test==0)} Authentic, {sum(y_test==1)} Wav2Lip Manipulated")

    # 3. Generate Final Multimodal Test Predictions
    X_meta_test = build_meta_features(p_vis_test, p_aud_test)
    p_fused_test = meta_model.predict_proba(X_meta_test)[:, 1]
    pred_fused_test = (p_fused_test >= 0.50).astype(int)

    # Also evaluate simple average and max disjunction for comparative transparency
    p_avg_test = (p_vis_test + p_aud_test) / 2.0
    p_max_test = np.maximum(p_vis_test, p_aud_test)

    # 4. Save final_test_predictions.csv
    test_merged["prob_vis"] = p_vis_test
    test_merged["prob_aud"] = p_aud_test
    test_merged["prob_fused"] = p_fused_test
    test_merged["pred_fused"] = pred_fused_test
    test_merged["correct_fused"] = (pred_fused_test == y_test).astype(int)
    test_merged["prob_late_avg"] = p_avg_test
    test_merged["prob_late_max"] = p_max_test

    test_merged.to_csv(FINAL_TEST_PRED_CSV, index=False)
    print(f"Saved final test predictions to: {FINAL_TEST_PRED_CSV}")

    # 5. Compute Comprehensive Metrics
    def compute_all_metrics(y_true, probs, preds, name):
        acc = accuracy_score(y_true, preds)
        bacc = balanced_accuracy_score(y_true, preds)
        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        spec = tn / (tn + fp)
        fpr = fp / (tn + fp)
        fnr = fn / (tp + fn)
        f1 = f1_score(y_true, preds)
        auc = roc_auc_score(y_true, probs)
        brier = brier_score_loss(y_true, probs)
        ece = compute_ece(y_true, probs)
        
        # CIs
        _, acc_lo, acc_hi = wilson_score_interval(int(tp + tn), len(y_true))
        _, rec_lo, rec_hi = wilson_score_interval(int(tp), int(tp + fn))
        _, spec_lo, spec_hi = wilson_score_interval(int(tn), int(tn + fp))
        auc_lo, auc_hi = bootstrap_roc_auc_ci(y_true, probs, n_bootstraps=5000)

        return {
            "Model": name,
            "Accuracy": acc, "Acc_CI": (acc_lo, acc_hi),
            "Balanced_Accuracy": bacc,
            "Recall (Wav2Lip)": rec, "Rec_CI": (rec_lo, rec_hi),
            "Specificity (Authentic)": spec, "Spec_CI": (spec_lo, spec_hi),
            "Precision": prec,
            "F1_Score": f1,
            "ROC_AUC": auc, "AUC_CI": (auc_lo, auc_hi),
            "Brier_Score": brier,
            "ECE": ece,
            "TP": tp, "FP": fp, "TN": tn, "FN": fn
        }

    m_vis = compute_all_metrics(y_test, p_vis_test, (p_vis_test >= 0.50).astype(int), "Visual-Only (Config C)")
    m_aud = compute_all_metrics(y_test, p_aud_test, (p_aud_test >= 0.50).astype(int), "Audio-Only Baseline")
    m_fused = compute_all_metrics(y_test, p_fused_test, pred_fused_test, "Multimodal Stacking (Selected)")
    m_avg = compute_all_metrics(y_test, p_avg_test, (p_avg_test >= 0.50).astype(int), "Late Fusion (Simple Average)")
    m_max = compute_all_metrics(y_test, p_max_test, (p_max_test >= 0.50).astype(int), "Late Fusion (Max Disjunction)")

    summary_list = [m_vis, m_aud, m_fused, m_avg, m_max]

    print("\n" + "=" * 90)
    print("FINAL INDEPENDENT EVALUATION RESULTS ON SEALED 300-CLIP TEST SET (WAV2LIP VS AUTHENTIC)")
    print("=" * 90)
    for m in summary_list:
        print(f"\n--- {m['Model']} ---")
        print(f"  Accuracy:          {m['Accuracy']*100:.2f}% (95% CI: [{m['Acc_CI'][0]*100:.2f}%, {m['Acc_CI'][1]*100:.2f}%]) | {m['TP']+m['TN']}/300")
        print(f"  Balanced Accuracy: {m['Balanced_Accuracy']*100:.2f}%")
        print(f"  Wav2Lip Recall:    {m['Recall (Wav2Lip)']*100:.2f}% (95% CI: [{m['Rec_CI'][0]*100:.2f}%, {m['Rec_CI'][1]*100:.2f}%]) | {m['TP']}/150")
        print(f"  Specificity:       {m['Specificity (Authentic)']*100:.2f}% (95% CI: [{m['Spec_CI'][0]*100:.2f}%, {m['Spec_CI'][1]*100:.2f}%]) | {m['TN']}/150")
        print(f"  Precision:         {m['Precision']*100:.2f}% | F1-Score: {m['F1_Score']*100:.2f}%")
        print(f"  ROC-AUC:           {m['ROC_AUC']:.4f} (95% CI: [{m['AUC_CI'][0]:.4f}, {m['AUC_CI'][1]:.4f}])")
        print(f"  Brier Score:       {m['Brier_Score']:.4f} | ECE: {m['ECE']:.4f}")
        print(f"  Confusion Matrix:  TP={m['TP']}, FP={m['FP']}, TN={m['TN']}, FN={m['FN']}")

    # 6. Plot Confusion Matrix
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    cm_models = [
        ("Visual-Only (Config C)", m_vis, axes[0]),
        ("Audio-Only Baseline", m_aud, axes[1]),
        ("Multimodal Stacking (Selected)", m_fused, axes[2])
    ]

    for title, m, ax in cm_models:
        cm = np.array([[m['TN'], m['FP']], [m['FN'], m['TP']]])
        im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Real (0)", "Pred Fake (1)"], fontsize=10)
        ax.set_yticklabels(["True Real (0)", "True Fake (1)"], fontsize=10)
        ax.set_ylabel("True Ground Truth", fontsize=10)
        ax.set_xlabel("Model Prediction", fontsize=10)

        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = val / 150.0 * 100.0
                color = "white" if val > 80 else "black"
                ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    plt.tight_layout()
    cm_path = EXP_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"\nSaved confusion matrix plot to: {cm_path}")

    # 7. Plot ROC Curves
    plt.figure(figsize=(8, 7))
    fpr_v, tpr_v, _ = roc_curve(y_test, p_vis_test)
    fpr_a, tpr_a, _ = roc_curve(y_test, p_aud_test)
    fpr_f, tpr_f, _ = roc_curve(y_test, p_fused_test)
    fpr_max, tpr_max, _ = roc_curve(y_test, p_max_test)

    plt.plot(fpr_v, tpr_v, color="#2b5c8f", lw=2.5, label=f"Visual Config C (AUC = {m_vis['ROC_AUC']:.4f})")
    plt.plot(fpr_a, tpr_a, color="#d95f02", lw=2, linestyle="--", label=f"Audio-Only Baseline (AUC = {m_aud['ROC_AUC']:.4f})")
    plt.plot(fpr_f, tpr_f, color="#1b9e77", lw=3, label=f"Multimodal Stacking (AUC = {m_fused['ROC_AUC']:.4f})")
    plt.plot(fpr_max, tpr_max, color="#7570b3", lw=2, linestyle=":", label=f"Max Disjunctive Fusion (AUC = {m_max['ROC_AUC']:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.5000)")

    plt.title("ROC Curves on Sealed Independent Test Cohort (N = 300)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Wav2Lip Recall)", fontsize=11)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    roc_path = EXP_DIR / "roc_curve.png"
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"Saved ROC curve plot to: {roc_path}")

if __name__ == "__main__":
    main()
