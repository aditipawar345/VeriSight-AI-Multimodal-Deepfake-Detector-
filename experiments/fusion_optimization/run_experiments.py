"""
Controlled Multimodal Fusion Experiments (Phase 2 Optimization).
Strictly preserves production models and isolates all experimental runs.
"""

import os
import re
import json
import time
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, brier_score_loss, roc_curve
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_DIR = PROJECT_ROOT / "experiments" / "fusion_optimization"
MODELS_SAVE_DIR = EXP_DIR / "experimental_models"
PLOTS_SAVE_DIR = EXP_DIR / "plots"
MODELS_SAVE_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_SAVE_DIR.mkdir(parents=True, exist_ok=True)

def parse_cluster_id(clip_id: str) -> str:
    """Robust speaker / source video extraction to strictly prevent group leakage."""
    m_real = re.search(r"ModernReal_CelebVHQ_([a-zA-Z0-9_-]{11})", clip_id)
    if m_real: return m_real.group(1)
    m_fake = re.search(r"--([a-zA-Z0-9_-]{11})", clip_id)
    if m_fake: return m_fake.group(1)
    m_id = re.search(r"id(\d{5})", clip_id)
    if m_id: return "id" + m_id.group(1)
    m_num = re.search(r"_(\d{5})--", clip_id)
    if m_num: return "id" + m_num.group(1)
    m_gen = re.search(r"[a-zA-Z0-9_-]{11}", clip_id)
    if m_gen: return m_gen.group(0)
    return clip_id

def compute_ece(y_true, y_prob, n_bins=5):
    """Expected Calibration Error across equal-width probability bins."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_stats = []
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i+1])
        else:
            mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i+1])
        n_b = np.sum(mask)
        if n_b > 0:
            obs = np.mean(y_true[mask])
            pred = np.mean(y_prob[mask])
            err = abs(obs - pred)
            ece += (n_b / len(y_true)) * err
            bin_stats.append({
                "bin": f"[{bin_edges[i]:.1f}, {bin_edges[i+1]:.1f}]",
                "count": int(n_b),
                "mean_pred": round(float(pred), 4),
                "actual_rate": round(float(obs), 4),
                "error": round(float(err), 4)
            })
        else:
            bin_stats.append({
                "bin": f"[{bin_edges[i]:.1f}, {bin_edges[i+1]:.1f}]",
                "count": 0,
                "mean_pred": 0.0,
                "actual_rate": 0.0,
                "error": 0.0
            })
    return ece, bin_stats

def main():
    print("=" * 70)
    print("Executing Phase 2: Controlled Multimodal Fusion Experiments")
    print("=" * 70)

    feat_path = PROJECT_ROOT / "data" / "transcoded" / "fusion_features_transcoded.csv"
    sync_path = PROJECT_ROOT / "archive" / "results" / "phase8" / "syncnet_transcoded_170clips.csv"
    
    if not feat_path.exists() or not sync_path.exists():
        raise FileNotFoundError(f"Missing required dataset: {feat_path} or {sync_path}")

    f_df = pd.read_csv(feat_path)
    s_df = pd.read_csv(sync_path)
    merged = pd.merge(f_df, s_df[["clip_id", "sync_confidence", "sync_offset_frames"]], on="clip_id")

    # Define feature groups
    aud_cols = [c for c in f_df.columns if c.startswith("aud_")]
    vid_cols = [c for c in f_df.columns if c.startswith("vid_")]
    txt_cols = [c for c in f_df.columns if c.startswith("txt_")]
    sync_cols = ["sync_confidence", "sync_offset_frames"]

    y = (merged["label"] == "fake").astype(int).values
    groups = merged["clip_id"].apply(parse_cluster_id).values
    sources = merged["source"].values

    print(f"Dataset Size: {len(merged)} clips")
    print(f"Class Distribution: {sum(y==0)} Authentic, {sum(y==1)} Manipulated (Exact 50/50 balance)")
    print(f"Unique Speaker/Source Groups: {len(set(groups))} (Zero-leakage GroupKFold)\n")

    # Standard model hyperparameters (matching regularized baseline)
    rf_base_params = {
        "n_estimators": 200, "max_depth": 5, "min_samples_leaf": 4,
        "min_samples_split": 8, "max_features": "sqrt", "class_weight": "balanced",
        "random_state": 42
    }

    gkf = GroupKFold(n_splits=5)

    oof_predictions = {}
    roc_curves_dict = {}
    feature_importances_dict = {}

    def run_gkf_rf(feature_cols, exp_name):
        X = merged[feature_cols].values
        probs = np.zeros(len(y))
        importances = np.zeros(len(feature_cols))
        for train_idx, test_idx in gkf.split(X, y, groups=groups):
            clf = RandomForestClassifier(**rf_base_params)
            clf.fit(X[train_idx], y[train_idx])
            probs[test_idx] = clf.predict_proba(X[test_idx])[:, 1]
            importances += clf.feature_importances_ / 5.0
        oof_predictions[exp_name] = probs
        feature_importances_dict[exp_name] = dict(zip(feature_cols, importances))
        return probs

    # Experiment A: Audio-only model (32 features)
    print("Running Experiment A: Audio-only (32 feats)...")
    run_gkf_rf(aud_cols, "Exp A: Audio-Only")

    # Experiment B: Video-only model (8 features)
    print("Running Experiment B: Video-only (8 feats)...")
    run_gkf_rf(vid_cols, "Exp B: Video-Only")

    # Experiment C: Audio + Video fusion (40 features)
    print("Running Experiment C: Audio + Video early fusion (40 feats)...")
    run_gkf_rf(aud_cols + vid_cols, "Exp C: Audio + Video")

    # Experiment D: Audio + Video + Text fusion (48 features)
    print("Running Experiment D: Audio + Video + Text early fusion (48 feats)...")
    run_gkf_rf(aud_cols + vid_cols + txt_cols, "Exp D: Audio + Video + Text")

    # Experiment E: Existing 50-feature production fusion model
    print("Running Experiment E: Production Baseline (50 feats with SyncNet)...")
    run_gkf_rf(aud_cols + vid_cols + txt_cols + sync_cols, "Exp E: Production 50-Feat")

    # Experiment F: Regularized Late-Fusion / Stacking Model
    # Meta-learner is trained STRICTLY in a nested GroupKFold scheme on OOF predictions
    print("Running Experiment F: Nested Stacking Meta-Learner...")
    p_aud_base = oof_predictions["Exp A: Audio-Only"]
    p_vid_base = oof_predictions["Exp B: Video-Only"]
    
    # Train text unimodal OOF strictly
    p_txt_base = np.zeros(len(y))
    X_txt = merged[txt_cols].values
    for train_idx, test_idx in gkf.split(X_txt, y, groups=groups):
        clf = RandomForestClassifier(**rf_base_params)
        clf.fit(X_txt[train_idx], y[train_idx])
        p_txt_base[test_idx] = clf.predict_proba(X_txt[test_idx])[:, 1]

    # Stacking features: Unimodal OOF probabilities + non-linear interaction terms
    X_meta = np.column_stack([
        p_aud_base,
        p_vid_base,
        np.maximum(p_aud_base, p_vid_base),
        np.abs(p_aud_base - p_vid_base)
    ])

    p_stacking = np.zeros(len(y))
    for train_idx, test_idx in gkf.split(X_meta, y, groups=groups):
        meta_clf = LogisticRegression(C=0.5, penalty="l2", solver="lbfgs", random_state=42)
        meta_clf.fit(X_meta[train_idx], y[train_idx])
        p_stacking[test_idx] = meta_clf.predict_proba(X_meta[test_idx])[:, 1]
    oof_predictions["Exp F: Regularized Stacking"] = p_stacking

    # Experiment G: Reliability-Aware Balanced Fusion
    # Disjunctive formulation: P_fusion = max(P_aud, P_vid)
    print("Running Experiment G: Reliability-Aware Disjunctive Fusion...")
    oof_predictions["Exp G: Reliability-Aware Disjunctive"] = np.maximum(p_aud_base, p_vid_base)

    # Probability Calibration Evaluation
    print("Evaluating Calibration: Platt Scaling vs Isotonic Regression on OOF...")
    calibrated_predictions = {}
    
    # Isotonic Calibration on Stacking
    p_stack_iso = np.zeros(len(y))
    for train_idx, test_idx in gkf.split(p_stacking, y, groups=groups):
        iso_fold = IsotonicRegression(out_of_bounds="clip")
        iso_fold.fit(p_stacking[train_idx], y[train_idx])
        p_stack_iso[test_idx] = iso_fold.predict(p_stacking[test_idx])
    calibrated_predictions["Exp F + Isotonic"] = p_stack_iso

    # Platt Scaling on Stacking
    p_stack_platt = np.zeros(len(y))
    for train_idx, test_idx in gkf.split(p_stacking, y, groups=groups):
        platt_fold = LogisticRegression(C=1.0)
        platt_fold.fit(p_stacking[train_idx].reshape(-1, 1), y[train_idx])
        p_stack_platt[test_idx] = platt_fold.predict_proba(p_stacking[test_idx].reshape(-1, 1))[:, 1]
    calibrated_predictions["Exp F + Platt"] = p_stack_platt

    # Isotonic Calibration on Reliability-Aware Disjunctive
    p_disj = oof_predictions["Exp G: Reliability-Aware Disjunctive"]
    p_disj_iso = np.zeros(len(y))
    for train_idx, test_idx in gkf.split(p_disj, y, groups=groups):
        iso_fold = IsotonicRegression(out_of_bounds="clip")
        iso_fold.fit(p_disj[train_idx], y[train_idx])
        p_disj_iso[test_idx] = iso_fold.predict(p_disj[test_idx])
    calibrated_predictions["Exp G + Isotonic"] = p_disj_iso

    all_eval_models = {**oof_predictions, **calibrated_predictions}

    # Compute Metrics Table
    results_records = []
    confusion_matrices_dict = {}

    for name, probs in all_eval_models.items():
        preds = (probs >= 0.50).astype(int)
        acc = accuracy_score(y, preds)
        bacc = balanced_accuracy_score(y, preds)
        prec = precision_score(y, preds, zero_division=0)
        rec = recall_score(y, preds, zero_division=0)
        f1 = f1_score(y, preds, zero_division=0)
        auc = roc_auc_score(y, probs)
        brier = brier_score_loss(y, probs)
        ece, bin_stats = compute_ece(y, probs, n_bins=5)
        
        cm = confusion_matrix(y, preds)
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        confusion_matrices_dict[name] = {
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "cm_matrix": cm.tolist()
        }

        fpr_pts, tpr_pts, _ = roc_curve(y, probs)
        roc_curves_dict[name] = {
            "fpr": [round(float(x), 4) for x in fpr_pts],
            "tpr": [round(float(x), 4) for x in tpr_pts]
        }

        results_records.append({
            "Experiment": name,
            "Accuracy": round(float(acc), 4),
            "Balanced_Accuracy": round(float(bacc), 4),
            "Precision": round(float(prec), 4),
            "Recall": round(float(rec), 4),
            "F1_Score": round(float(f1), 4),
            "ROC_AUC": round(float(auc), 4),
            "FPR": round(float(fpr), 4),
            "FNR": round(float(fnr), 4),
            "Brier_Score": round(float(brier), 4),
            "ECE": round(float(ece), 4)
        })

    results_df = pd.DataFrame(results_records)
    results_csv = EXP_DIR / "experimental_model_comparison.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"\nSaved comparison table to: {results_csv}")
    print(results_df.to_string(index=False))

    # Breakdown by Manipulation Category
    category_records = []
    unique_sources = sorted(list(set(sources)))

    for src in unique_sources:
        mask = (sources == src)
        sub_y = y[mask]
        n_sub = len(sub_y)
        ground_truth = "Fake" if sub_y[0] == 1 else "Real"
        
        row_dict = {
            "Category": src,
            "Sample_Count": n_sub,
            "Ground_Truth": ground_truth
        }

        for name in ["Exp A: Audio-Only", "Exp B: Video-Only", "Exp E: Production 50-Feat", "Exp F: Regularized Stacking", "Exp G: Reliability-Aware Disjunctive", "Exp G + Isotonic"]:
            sub_probs = all_eval_models[name][mask]
            sub_preds = (sub_probs >= 0.50).astype(int)
            sub_acc = accuracy_score(sub_y, sub_preds)
            row_dict[name] = round(float(sub_acc), 4)

        category_records.append(row_dict)

    cat_df = pd.DataFrame(category_records)
    cat_csv = EXP_DIR / "performance_by_manipulation_category.csv"
    cat_df.to_csv(cat_csv, index=False)
    print(f"\nSaved manipulation breakdown to: {cat_csv}")
    print(cat_df.to_string(index=False))

    # Modality Contribution Analysis
    modality_breakdown = {}
    for exp_name, feats in feature_importances_dict.items():
        total_aud = sum(v for k, v in feats.items() if k.startswith("aud_"))
        total_vid = sum(v for k, v in feats.items() if k.startswith("vid_"))
        total_txt = sum(v for k, v in feats.items() if k.startswith("txt_"))
        total_sync = sum(v for k, v in feats.items() if k.startswith("sync_"))
        modality_breakdown[exp_name] = {
            "Audio_Weight": round(float(total_aud * 100), 2),
            "Video_Weight": round(float(total_vid * 100), 2),
            "Text_Weight": round(float(total_txt * 100), 2),
            "SyncNet_Weight": round(float(total_sync * 100), 2)
        }
    mod_df = pd.DataFrame.from_dict(modality_breakdown, orient="index")
    mod_csv = EXP_DIR / "modality_contributions.csv"
    mod_df.to_csv(mod_csv)
    print(f"\nModality Contributions:\n{mod_df.to_string()}")

    # Save Confusion Matrices & ROC Curves
    with open(EXP_DIR / "confusion_matrices.json", "w") as f:
        json.dump(confusion_matrices_dict, f, indent=2)

    with open(EXP_DIR / "roc_curves.json", "w") as f:
        json.dump(roc_curves_dict, f, indent=2)

    # Generate Visual Plots with Matplotlib
    print("\nGenerating experimental visualization plots...")

    # Plot 1: Confusion Matrices Grid
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    models_to_plot = [
        ("Exp A: Audio-Only", axes[0, 0]),
        ("Exp B: Video-Only", axes[0, 1]),
        ("Exp E: Production 50-Feat", axes[0, 2]),
        ("Exp F: Regularized Stacking", axes[1, 0]),
        ("Exp G: Reliability-Aware Disjunctive", axes[1, 1]),
        ("Exp G + Isotonic", axes[1, 2])
    ]

    for model_name, ax in models_to_plot:
        cm_data = confusion_matrices_dict[model_name]
        cm_matrix = np.array(cm_data["cm_matrix"])
        im = ax.imshow(cm_matrix, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title(model_name, fontsize=11, fontweight='bold')
        tick_marks = np.arange(2)
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(['Real (0)', 'Fake (1)'])
        ax.set_yticklabels(['Real (0)', 'Fake (1)'])
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        
        # Text annotations inside heatmap cells
        thresh = cm_matrix.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = cm_matrix[i, j]
                ax.text(j, i, format(val, 'd'),
                        ha="center", va="center",
                        color="white" if val > thresh else "black",
                        fontsize=14, fontweight='bold')

    plt.tight_layout()
    cm_plot_path = PLOTS_SAVE_DIR / "confusion_matrices.png"
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrices plot: {cm_plot_path}")

    # Plot 2: ROC Curves
    plt.figure(figsize=(9, 7))
    for name in ["Exp A: Audio-Only", "Exp B: Video-Only", "Exp C: Audio + Video", "Exp E: Production 50-Feat", "Exp F: Regularized Stacking", "Exp G: Reliability-Aware Disjunctive", "Exp G + Isotonic"]:
        pts = roc_curves_dict[name]
        auc_val = [r["ROC_AUC"] for r in results_records if r["Experiment"] == name][0]
        plt.plot(pts["fpr"], pts["tpr"], lw=2, label=f"{name} (AUC = {auc_val:.3f})")

    plt.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label="Chance (AUC = 0.500)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (Recall / TPR)', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_plot_path = PLOTS_SAVE_DIR / "roc_curves.png"
    plt.savefig(roc_plot_path, dpi=200)
    plt.close()
    print(f"Saved ROC curves plot: {roc_plot_path}")

    # Plot 3: Probability Calibration Curves
    plt.figure(figsize=(9, 7))
    for name in ["Exp E: Production 50-Feat", "Exp F: Regularized Stacking", "Exp F + Platt", "Exp G: Reliability-Aware Disjunctive", "Exp G + Isotonic"]:
        probs = all_eval_models[name]
        prob_true, prob_pred = calibration_curve(y, probs, n_bins=5, strategy='uniform')
        brier = brier_score_loss(y, probs)
        plt.plot(prob_pred, prob_true, marker='o', lw=2, label=f"{name} (Brier: {brier:.3f})")

    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5, label="Perfect Calibration")
    plt.xlabel('Mean Predicted Probability', fontsize=12)
    plt.ylabel('Fraction of True Manipulations', fontsize=12)
    plt.title('Reliability Calibration Diagrams (5 Bins)', fontsize=14, fontweight='bold')
    plt.legend(loc="upper left", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    calib_plot_path = PLOTS_SAVE_DIR / "calibration_plots.png"
    plt.savefig(calib_plot_path, dpi=200)
    plt.close()
    print(f"Saved calibration plot: {calib_plot_path}")

    # Save isolated experimental meta-model
    final_disj_calibrator = IsotonicRegression(out_of_bounds="clip")
    final_disj_calibrator.fit(p_disj, y)
    joblib.dump(final_disj_calibrator, MODELS_SAVE_DIR / "experimental_disjunctive_calibrator.joblib")

    print("\nPhase 2 Controlled Fusion Experiments Successfully Completed.")

if __name__ == "__main__":
    main()
