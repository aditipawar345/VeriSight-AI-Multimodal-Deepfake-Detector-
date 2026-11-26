"""
Phase 3: Video Feature Ablation Experiments and Evaluation.
Compares:
  A. Baseline 8 Video Features
  B. Baseline + Facial Landmark Dynamics (17 feats)
  C. Baseline + Temporal Motion (14 feats)
  D. Baseline + Facial Texture (14 feats)
  E. Combined Expanded Video Features (29 feats)
  F. Combined Video + Audio-Visual Synchronization (33 feats)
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
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, brier_score_loss, roc_curve
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_DIR = PROJECT_ROOT / "experiments" / "video_expansion"
PLOTS_DIR = EXP_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
EXP_CSV = EXP_DIR / "expanded_features_transcoded.csv"

def parse_cluster_id(clip_id: str) -> str:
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

def main():
    print("=" * 75)
    print("Phase 3: Video Feature Expansion Ablation & Evaluation")
    print("=" * 75)

    if not EXP_CSV.exists():
        raise FileNotFoundError(f"Feature CSV not found: {EXP_CSV}")

    df = pd.read_csv(EXP_CSV)
    print(f"Loaded {len(df)} samples from {EXP_CSV}")

    # Remove incomplete rows if any
    df = df.dropna(subset=["vid_mar_mean"]).reset_index(drop=True)
    y = (df["label"] == "fake").astype(int).values
    groups = df["clip_id"].apply(parse_cluster_id).values
    sources = df["source"].values

    print(f"Valid Samples: {len(df)} ({sum(y==0)} Authentic, {sum(y==1)} Manipulated)")
    print(f"Unique Speaker/Source Groups: {len(set(groups))}\n")

    # Feature sets
    feats_baseline = [
        "vid_mar_mean", "vid_mar_std", "vid_mar_min", "vid_mar_max",
        "vid_mar_range", "vid_mar_median", "vid_mar_frame_diff_mean", "vid_lip_jitter_mean"
    ]

    feats_dynamics = [
        "vid_ear_mean", "vid_ear_std", "vid_ear_min", "vid_blink_count",
        "vid_eyebrow_elevation_mean", "vid_eyebrow_elevation_std", "vid_eyebrow_asymmetry_mean",
        "vid_lip_velocity_std", "vid_landmark_stability"
    ]

    feats_motion = [
        "vid_motion_mag_mean", "vid_motion_mag_std", "vid_mouth_motion_ratio",
        "vid_motion_direction_entropy", "vid_frame_diff_mean", "vid_frame_diff_std"
    ]

    feats_texture = [
        "vid_texture_laplacian_mean", "vid_texture_laplacian_std", "vid_boundary_gradient_contrast",
        "vid_color_saturation_mean", "vid_color_saturation_std", "vid_temporal_texture_delta"
    ]

    feats_av_sync = [
        "av_sync_pearson_corr", "av_sync_max_cross_corr", "av_sync_best_lag_ms", "av_sync_energy_flux_ratio"
    ]

    ablation_configs = {
        "Config A: Baseline (8 feats)": feats_baseline,
        "Config B: Baseline + Landmark Dynamics (17 feats)": feats_baseline + feats_dynamics,
        "Config C: Baseline + Temporal Motion (14 feats)": feats_baseline + feats_motion,
        "Config D: Baseline + Facial Texture (14 feats)": feats_baseline + feats_texture,
        "Config E: Combined Video Features (29 feats)": feats_baseline + feats_dynamics + feats_motion + feats_texture,
        "Config F: Combined Video + AV Sync (33 feats)": feats_baseline + feats_dynamics + feats_motion + feats_texture + feats_av_sync,
    }

    rf_params = {
        "n_estimators": 200, "max_depth": 5, "min_samples_leaf": 4,
        "min_samples_split": 8, "max_features": "sqrt", "class_weight": "balanced",
        "random_state": 42
    }

    gkf = GroupKFold(n_splits=5)

    oof_probs = {}
    roc_curves_dict = {}
    confusion_dict = {}
    results_records = []
    feature_importances = {}

    for config_name, feature_list in ablation_configs.items():
        print(f"Evaluating {config_name}...")
        X = df[feature_list].values
        # Handle nan/inf
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        probs = np.zeros(len(y))
        fold_importances = np.zeros(len(feature_list))

        for train_idx, test_idx in gkf.split(X, y, groups=groups):
            clf = RandomForestClassifier(**rf_params)
            clf.fit(X[train_idx], y[train_idx])
            probs[test_idx] = clf.predict_proba(X[test_idx])[:, 1]
            fold_importances += clf.feature_importances_ / 5.0

        oof_probs[config_name] = probs
        feature_importances[config_name] = dict(zip(feature_list, fold_importances))

        preds = (probs >= 0.50).astype(int)
        acc = accuracy_score(y, preds)
        bacc = balanced_accuracy_score(y, preds)
        prec = precision_score(y, preds, zero_division=0)
        rec = recall_score(y, preds, zero_division=0)
        f1 = f1_score(y, preds, zero_division=0)
        auc = roc_auc_score(y, probs)
        brier = brier_score_loss(y, probs)

        cm = confusion_matrix(y, preds)
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        confusion_dict[config_name] = {
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "cm_matrix": cm.tolist()
        }

        fpr_pts, tpr_pts, _ = roc_curve(y, probs)
        roc_curves_dict[config_name] = {
            "fpr": [round(float(x), 4) for x in fpr_pts],
            "tpr": [round(float(x), 4) for x in tpr_pts]
        }

        results_records.append({
            "Configuration": config_name,
            "Num_Features": len(feature_list),
            "Accuracy": round(float(acc), 4),
            "Balanced_Accuracy": round(float(bacc), 4),
            "Precision": round(float(prec), 4),
            "Recall": round(float(rec), 4),
            "F1_Score": round(float(f1), 4),
            "ROC_AUC": round(float(auc), 4),
            "FPR": round(float(fpr), 4),
            "FNR": round(float(fnr), 4),
            "Brier_Score": round(float(brier), 4)
        })

    results_df = pd.DataFrame(results_records)
    results_csv = EXP_DIR / "video_ablation_comparison.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"\nSaved ablation comparison to: {results_csv}")
    print(results_df.to_string(index=False))

    # Category breakdown
    cat_records = []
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

        for config_name in ablation_configs.keys():
            sub_probs = oof_probs[config_name][mask]
            sub_preds = (sub_probs >= 0.50).astype(int)
            sub_acc = accuracy_score(sub_y, sub_preds)
            row_dict[config_name] = round(float(sub_acc), 4)

        cat_records.append(row_dict)

    cat_df = pd.DataFrame(cat_records)
    cat_csv = EXP_DIR / "video_ablation_by_category.csv"
    cat_df.to_csv(cat_csv, index=False)
    print(f"\nSaved manipulation category breakdown to: {cat_csv}")
    print(cat_df.to_string(index=False))

    # Feature Importance for Configuration F (Full 33 features)
    full_fi = feature_importances["Config F: Combined Video + AV Sync (33 feats)"]
    sorted_fi = sorted(full_fi.items(), key=lambda x: -x[1])
    fi_df = pd.DataFrame(sorted_fi, columns=["Feature", "Gini_Importance"])
    fi_df["Cumulative_Importance"] = fi_df["Gini_Importance"].cumsum()
    fi_csv = EXP_DIR / "expanded_feature_importance.csv"
    fi_df.to_csv(fi_csv, index=False)
    print(f"\nTop 15 Most Important Features:\n{fi_df.head(15).to_string(index=False)}")

    # Save JSON data
    with open(EXP_DIR / "confusion_matrices.json", "w") as f:
        json.dump(confusion_dict, f, indent=2)
    with open(EXP_DIR / "roc_curves.json", "w") as f:
        json.dump(roc_curves_dict, f, indent=2)

    # Plot 1: Feature Importance Bar Chart
    plt.figure(figsize=(10, 8))
    top_fi = fi_df.head(20).iloc[::-1]
    plt.barh(top_fi["Feature"], top_fi["Gini_Importance"], color="#3b82f6")
    plt.xlabel("Gini Feature Importance", fontsize=11)
    plt.title("Top 20 Expanded Video Features (GroupKFold Cross-Validated)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fi_plot = PLOTS_DIR / "feature_importance_top20.png"
    plt.savefig(fi_plot, dpi=200)
    plt.close()

    # Plot 2: ROC Curves
    plt.figure(figsize=(9, 7))
    for config_name in ablation_configs.keys():
        pts = roc_curves_dict[config_name]
        auc_val = [r["ROC_AUC"] for r in results_records if r["Configuration"] == config_name][0]
        plt.plot(pts["fpr"], pts["tpr"], lw=2, label=f"{config_name} (AUC={auc_val:.3f})")

    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5, label="Chance (AUC=0.500)")
    plt.xlabel("False Positive Rate (FPR)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall / TPR)", fontsize=11)
    plt.title("Video Feature Ablation: ROC Curves Comparison", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_plot = PLOTS_DIR / "video_ablation_roc_curves.png"
    plt.savefig(roc_plot, dpi=200)
    plt.close()

    # Plot 3: Confusion Matrices Grid
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    grid_configs = [
        ("Config A: Baseline (8 feats)", axes[0, 0]),
        ("Config B: Baseline + Landmark Dynamics (17 feats)", axes[0, 1]),
        ("Config C: Baseline + Temporal Motion (14 feats)", axes[0, 2]),
        ("Config D: Baseline + Facial Texture (14 feats)", axes[1, 0]),
        ("Config E: Combined Video Features (29 feats)", axes[1, 1]),
        ("Config F: Combined Video + AV Sync (33 feats)", axes[1, 2]),
    ]

    for name, ax in grid_configs:
        cm_matrix = np.array(confusion_dict[name]["cm_matrix"])
        ax.imshow(cm_matrix, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title(name, fontsize=10, fontweight='bold')
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Real (0)', 'Fake (1)'])
        ax.set_yticklabels(['Real (0)', 'Fake (1)'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        thresh = cm_matrix.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = cm_matrix[i, j]
                ax.text(j, i, format(val, 'd'), ha="center", va="center",
                        color="white" if val > thresh else "black", fontsize=14, fontweight='bold')

    plt.tight_layout()
    cm_plot = PLOTS_DIR / "video_ablation_confusion_matrices.png"
    plt.savefig(cm_plot, dpi=200)
    plt.close()

    print("\nPhase 3 Feature Ablation Evaluation Successfully Completed.")

if __name__ == "__main__":
    main()
