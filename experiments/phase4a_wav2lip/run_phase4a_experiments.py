"""
Phase 4A: Wav2Lip Failure Analysis & Visual-Only Detection Improvement.
Strictly visual features only (0% audio).
Completely isolated in experiments/phase4a_wav2lip/.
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

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, brier_score_loss, roc_curve
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PHASE4_DIR = PROJECT_ROOT / "experiments" / "phase4a_wav2lip"
PLOTS_DIR = PHASE4_DIR / "plots"
MODELS_DIR = PHASE4_DIR / "models"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

EXP_CSV = PROJECT_ROOT / "experiments" / "video_expansion" / "expanded_features_transcoded.csv"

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
    print("=" * 80)
    print("VeriSight AI – Phase 4A: Wav2Lip Failure Analysis & Visual-Only Detection")
    print("=" * 80)

    if not EXP_CSV.exists():
        raise FileNotFoundError(f"Feature CSV not found: {EXP_CSV}")

    df = pd.read_csv(EXP_CSV)
    df = df.dropna(subset=["vid_mar_mean"]).reset_index(drop=True)
    y = (df["label"] == "fake").astype(int).values
    groups = df["clip_id"].apply(parse_cluster_id).values
    sources = df["source"].values

    print(f"Total Evaluated Samples: {len(df)} ({sum(y==0)} Authentic, {sum(y==1)} Manipulated)")
    print(f"Wav2Lip (video_fake) Samples: {sum(sources == 'video_fake')}")
    print(f"Authentic Talking-Head Samples: {sum(np.isin(sources, ['real', 'CelebV-HQ (TalkingHead)']))}")
    print(f"Unique Speaker Groups: {len(set(groups))} (Zero-leakage GroupKFold)\n")

    # -------------------------------------------------------------
    # 1. Feature Subsets Definition (Strictly Visual - 0% Audio)
    # -------------------------------------------------------------
    feats_baseline = [
        "vid_mar_mean", "vid_mar_std", "vid_mar_min", "vid_mar_max",
        "vid_mar_range", "vid_mar_median", "vid_mar_frame_diff_mean", "vid_lip_jitter_mean"
    ]

    feats_dynamics = feats_baseline + [
        "vid_ear_mean", "vid_ear_std", "vid_ear_min", "vid_blink_count",
        "vid_eyebrow_elevation_mean", "vid_eyebrow_elevation_std", "vid_eyebrow_asymmetry_mean",
        "vid_lip_velocity_std", "vid_landmark_stability"
    ]

    feats_combined29 = [c for c in df.columns if c.startswith("vid_") and not c.endswith("_")]

    feats_selected14 = [
        "vid_mar_min", "vid_motion_direction_entropy", "vid_motion_mag_std", "vid_landmark_stability",
        "vid_ear_mean", "vid_mouth_motion_ratio", "vid_motion_mag_mean", "vid_mar_std",
        "vid_lip_jitter_mean", "vid_lip_velocity_std", "vid_mar_range", "vid_frame_diff_std",
        "vid_texture_laplacian_mean", "vid_ear_std"
    ]

    # -------------------------------------------------------------
    # 2. Wav2Lip Statistical Feature Separation & Failure Diagnostics
    # -------------------------------------------------------------
    print("Performing statistical feature separation analysis (Authentic vs Wav2Lip)...")
    real_df = df[df["source"].isin(["real", "CelebV-HQ (TalkingHead)"])]
    wav_df = df[df["source"] == "video_fake"]

    diff_records = []
    for c in feats_combined29:
        r_m, r_s = real_df[c].mean(), real_df[c].std()
        w_m, w_s = wav_df[c].mean(), wav_df[c].std()
        pooled_s = np.sqrt(((len(real_df)-1)*r_s**2 + (len(wav_df)-1)*w_s**2) / (len(real_df) + len(wav_df) - 2))
        cohens_d = (w_m - r_m) / (pooled_s + 1e-9)
        diff_records.append({
            "Feature": c,
            "Authentic_Mean": round(float(r_m), 4),
            "Authentic_Std": round(float(r_s), 4),
            "Wav2Lip_Mean": round(float(w_m), 4),
            "Wav2Lip_Std": round(float(w_s), 4),
            "Difference_%": round(float(((w_m - r_m) / (abs(r_m) + 1e-9)) * 100), 2),
            "Cohens_d": round(float(cohens_d), 3)
        })

    stat_df = pd.DataFrame(diff_records).sort_values(by="Cohens_d", key=abs, ascending=False)
    stat_csv = PHASE4_DIR / "feature_statistical_comparison.csv"
    stat_df.to_csv(stat_csv, index=False)
    print(f"Saved feature statistical comparison to: {stat_csv}")

    # -------------------------------------------------------------
    # 3. Model Training & Out-of-Fold Evaluation (Strictly Nested)
    # -------------------------------------------------------------
    rf_params = {
        "n_estimators": 200, "max_depth": 5, "min_samples_leaf": 4,
        "min_samples_split": 8, "max_features": "sqrt", "class_weight": "balanced",
        "random_state": 42
    }
    gb_params = {
        "n_estimators": 100, "max_depth": 3, "learning_rate": 0.05,
        "random_state": 42
    }

    gkf = GroupKFold(n_splits=5)

    oof_predictions = {}
    
    # Models A, B, C: Fixed domain-knowledge feature subsets (No feature-selection leakage)
    base_models = {
        "Model A: Baseline (8 feats)": (RandomForestClassifier, rf_params, feats_baseline),
        "Model B: Landmark Dynamics (17 feats)": (RandomForestClassifier, rf_params, feats_dynamics),
        "Model C: Combined Video (29 feats)": (RandomForestClassifier, rf_params, feats_combined29),
    }

    for name, (clf_cls, params, feat_list) in base_models.items():
        print(f"Training {name} with GroupKFold...")
        X = df[feat_list].values
        probs = np.zeros(len(y))
        for tr, te in gkf.split(X, y, groups=groups):
            clf = clf_cls(**params)
            clf.fit(X[tr], y[tr])
            probs[te] = clf.predict_proba(X[te])[:, 1]
        oof_predictions[name] = probs

    # Model D: Strictly Nested Feature Selection (SelectKBest fitted ONLY on training fold)
    print("Training Model D: Strictly Nested Selected GB-14 (Zero Feature-Selection Leakage)...")
    X_all = df[feats_combined29].values
    p_gb_nested = np.zeros(len(y))
    p_rf_nested = np.zeros(len(y))
    fold_selected_features = []

    for tr, te in gkf.split(X_all, y, groups=groups):
        # Fit selector solely on training split
        sel = SelectKBest(f_classif, k=14)
        X_tr_sel = sel.fit_transform(X_all[tr], y[tr])
        X_te_sel = sel.transform(X_all[te])
        
        # Track selected features per fold
        fold_feats = [feats_combined29[i] for i in sel.get_support(indices=True)]
        fold_selected_features.append(fold_feats)
        
        # Fit GB
        clf_gb = GradientBoostingClassifier(**gb_params)
        clf_gb.fit(X_tr_sel, y[tr])
        p_gb_nested[te] = clf_gb.predict_proba(X_te_sel)[:, 1]
        
        # Fit RF for ensemble
        clf_rf = RandomForestClassifier(**rf_params)
        clf_rf.fit(X_tr_sel, y[tr])
        p_rf_nested[te] = clf_rf.predict_proba(X_te_sel)[:, 1]

    oof_predictions["Model D: Strictly Nested Selected (14 feats)"] = p_gb_nested

    # Model E: Strictly Nested Ensemble Blend (RF-14 + GB-14)
    print("Evaluating Model E: Strictly Nested Ensemble Blend (RF-14 + GB-14)...")
    p_blend_nested = 0.5 * p_rf_nested + 0.5 * p_gb_nested
    oof_predictions["Model E: Strictly Nested Ensemble (RF+GB 14 feats)"] = p_blend_nested

    # -------------------------------------------------------------
    # 4. Compute Metrics & Comparison Table
    # -------------------------------------------------------------
    results_records = []
    confusion_dict = {}
    roc_curves_dict = {}

    for name, probs in oof_predictions.items():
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

        # Wav2Lip specific metrics
        wav_mask = (df["source"] == "video_fake")
        wav_preds = preds[wav_mask]
        wav_acc = accuracy_score(y[wav_mask], wav_preds)
        wav_detected = int(np.sum(wav_preds == 1))

        confusion_dict[name] = {
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "cm_matrix": cm.tolist()
        }

        fpr_pts, tpr_pts, _ = roc_curve(y, probs)
        roc_curves_dict[name] = {
            "fpr": [round(float(x), 4) for x in fpr_pts],
            "tpr": [round(float(x), 4) for x in tpr_pts]
        }

        results_records.append({
            "Model": name,
            "Accuracy": round(float(acc), 4),
            "Balanced_Accuracy": round(float(bacc), 4),
            "Precision": round(float(prec), 4),
            "Recall": round(float(rec), 4),
            "F1_Score": round(float(f1), 4),
            "ROC_AUC": round(float(auc), 4),
            "FPR": round(float(fpr), 4),
            "FNR": round(float(fnr), 4),
            "Brier_Score": round(float(brier), 4),
            "Wav2Lip_Accuracy": round(float(wav_acc), 4),
            "Wav2Lip_Detected": f"{wav_detected}/20"
        })

    comp_df = pd.DataFrame(results_records)
    comp_csv = PHASE4_DIR / "experimental_model_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)
    print(f"\nSaved model comparison table to: {comp_csv}")
    print(comp_df.to_string(index=False))

    # -------------------------------------------------------------
    # 5. Wav2Lip Detailed Prediction Audit CSV
    # -------------------------------------------------------------
    wav_audit_records = []
    wav_indices = np.where(df["source"] == "video_fake")[0]

    for idx in wav_indices:
        row = df.iloc[idx]
        rec_dict = {
            "clip_id": row["clip_id"],
            "ground_truth": "fake",
            "vid_mar_min": round(float(row["vid_mar_min"]), 4),
            "vid_motion_direction_entropy": round(float(row["vid_motion_direction_entropy"]), 4),
            "vid_mouth_motion_ratio": round(float(row["vid_mouth_motion_ratio"]), 4),
            "vid_texture_laplacian_mean": round(float(row["vid_texture_laplacian_mean"]), 2),
            "vid_landmark_stability": round(float(row["vid_landmark_stability"]), 4),
            "prob_Model_A": round(float(oof_predictions["Model A: Baseline (8 feats)"][idx]), 4),
            "pred_Model_A": int(oof_predictions["Model A: Baseline (8 feats)"][idx] >= 0.5),
            "prob_Model_C": round(float(oof_predictions["Model C: Combined Video (29 feats)"][idx]), 4),
            "pred_Model_C": int(oof_predictions["Model C: Combined Video (29 feats)"][idx] >= 0.5),
            "prob_Model_E": round(float(oof_predictions["Model E: Strictly Nested Ensemble (RF+GB 14 feats)"][idx]), 4),
            "pred_Model_E": int(oof_predictions["Model E: Strictly Nested Ensemble (RF+GB 14 feats)"][idx] >= 0.5),
            "ensemble_verdict": "Detected" if oof_predictions["Model E: Strictly Nested Ensemble (RF+GB 14 feats)"][idx] >= 0.5 else "Missed"
        }
        wav_audit_records.append(rec_dict)

    wav_audit_df = pd.DataFrame(wav_audit_records)
    wav_audit_csv = PHASE4_DIR / "wav2lip_detailed_predictions.csv"
    wav_audit_df.to_csv(wav_audit_csv, index=False)
    print(f"\nSaved Wav2Lip detailed predictions to: {wav_audit_csv}")

    # Complete Predictions Table (All 170 Clips)
    all_preds_df = df[["clip_id", "label", "source"]].copy()
    for name in oof_predictions.keys():
        all_preds_df[f"prob_{name}"] = np.round(oof_predictions[name], 4)
        all_preds_df[f"pred_{name}"] = (oof_predictions[name] >= 0.5).astype(int)
    all_preds_csv = PHASE4_DIR / "predictions_all_samples.csv"
    all_preds_df.to_csv(all_preds_csv, index=False)
    print(f"Saved complete prediction table to: {all_preds_csv}")

    # -------------------------------------------------------------
    # 6. Performance by Manipulation Category
    # -------------------------------------------------------------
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
        for name in oof_predictions.keys():
            sub_probs = oof_predictions[name][mask]
            sub_acc = accuracy_score(sub_y, (sub_probs >= 0.50).astype(int))
            row_dict[name] = round(float(sub_acc), 4)
        cat_records.append(row_dict)

    cat_df = pd.DataFrame(cat_records)
    cat_csv = PHASE4_DIR / "performance_by_manipulation_category.csv"
    cat_df.to_csv(cat_csv, index=False)
    print(f"\nSaved manipulation breakdown to: {cat_csv}")
    print(cat_df.to_string(index=False))

    # -------------------------------------------------------------
    # 7. Feature Importance Analysis for Reference 14 Features
    # -------------------------------------------------------------
    X14 = df[feats_selected14].values
    # Fit full reference models to inspect feature importance
    final_rf14 = RandomForestClassifier(**rf_params).fit(X14, y)
    final_gb14 = GradientBoostingClassifier(**gb_params).fit(X14, y)
    
    # Save isolated experimental models
    joblib.dump(final_rf14, MODELS_DIR / "experimental_visual_rf14.joblib")
    joblib.dump(final_gb14, MODELS_DIR / "experimental_visual_gb14.joblib")

    fi_rf = final_rf14.feature_importances_
    fi_gb = final_gb14.feature_importances_
    fi_avg = 0.5 * fi_rf + 0.5 * fi_gb

    fi_df = pd.DataFrame({
        "Feature": feats_selected14,
        "RF_Importance": np.round(fi_rf, 4),
        "GB_Importance": np.round(fi_gb, 4),
        "Ensemble_Average": np.round(fi_avg, 4)
    }).sort_values(by="Ensemble_Average", ascending=False).reset_index(drop=True)
    fi_df["Cumulative"] = np.round(fi_df["Ensemble_Average"].cumsum(), 4)
    fi_csv = PHASE4_DIR / "visual_feature_importance.csv"
    fi_df.to_csv(fi_csv, index=False)
    print(f"\nSaved feature importance analysis to: {fi_csv}")
    print(fi_df.to_string(index=False))

    # Save JSON data
    with open(PHASE4_DIR / "confusion_matrices.json", "w") as f:
        json.dump(confusion_dict, f, indent=2)
    with open(PHASE4_DIR / "roc_curves.json", "w") as f:
        json.dump(roc_curves_dict, f, indent=2)

    # -------------------------------------------------------------
    # 8. High-Resolution Visual Plots
    # -------------------------------------------------------------
    # Plot 1: Confusion Matrices Grid
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    plot_models = [
        ("Model A: Baseline (8 feats)", axes[0]),
        ("Model C: Combined Video (29 feats)", axes[1]),
        ("Model E: Strictly Nested Ensemble (RF+GB 14 feats)", axes[2])
    ]
    for name, ax in plot_models:
        cm_matrix = np.array(confusion_dict[name]["cm_matrix"])
        ax.imshow(cm_matrix, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Real (0)", "Fake (1)"])
        ax.set_yticklabels(["Real (0)", "Fake (1)"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        thresh = cm_matrix.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = cm_matrix[i, j]
                ax.text(j, i, format(val, 'd'), ha="center", va="center",
                        color="white" if val > thresh else "black", fontsize=14, fontweight="bold")
    plt.tight_layout()
    cm_plot = PLOTS_DIR / "confusion_matrices.png"
    plt.savefig(cm_plot, dpi=200)
    plt.close()

    # Plot 2: ROC Curves
    plt.figure(figsize=(9, 7))
    for name in oof_predictions.keys():
        pts = roc_curves_dict[name]
        auc_val = [r["ROC_AUC"] for r in results_records if r["Model"] == name][0]
        plt.plot(pts["fpr"], pts["tpr"], lw=2, label=f"{name} (AUC={auc_val:.3f})")
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5, label="Chance (AUC=0.500)")
    plt.xlabel("False Positive Rate (FPR)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall / TPR)", fontsize=11)
    plt.title("Visual-Only ROC Curves (Strictly GroupKFold Speaker-Isolated)", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=8.5)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_plot = PLOTS_DIR / "roc_curves.png"
    plt.savefig(roc_plot, dpi=200)
    plt.close()

    # Plot 3: Wav2Lip vs Authentic Feature Distributions
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    feature_dist_plots = [
        ("vid_mar_min", "Minimum Mouth Opening (MAR)", axes[0, 0]),
        ("vid_motion_direction_entropy", "Motion Direction Entropy", axes[0, 1]),
        ("vid_texture_laplacian_mean", "Face Texture Sharpness (Laplacian)", axes[1, 0]),
        ("vid_mouth_motion_ratio", "Mouth-to-Face Motion Ratio", axes[1, 1])
    ]
    for feat_col, title, ax in feature_dist_plots:
        r_vals = real_df[feat_col].dropna().values
        w_vals = wav_df[feat_col].dropna().values
        bp = ax.boxplot([r_vals, w_vals], patch_artist=True, tick_labels=["Authentic (n=85)", "Wav2Lip (n=20)"])
        bp['boxes'][0].set_facecolor('#93c5fd')
        bp['boxes'][1].set_facecolor('#fca5a5')
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.25)
    plt.tight_layout()
    dist_plot = PLOTS_DIR / "wav2lip_feature_distributions.png"
    plt.savefig(dist_plot, dpi=200)
    plt.close()

    # Plot 4: Visual Model Accuracy & Wav2Lip Detection Bar Comparison
    plt.figure(figsize=(10, 5.5))
    x_pos = np.arange(len(comp_df))
    width = 0.35
    plt.bar(x_pos - width/2, comp_df["Accuracy"] * 100, width, label="Overall Visual Accuracy (%)", color="#3b82f6")
    plt.bar(x_pos + width/2, comp_df["Wav2Lip_Accuracy"] * 100, width, label="Wav2Lip Detection Recall (%)", color="#ef4444")
    plt.xticks(x_pos, [m.split(":")[0] for m in comp_df["Model"]], fontsize=10)
    plt.ylabel("Percentage (%)", fontsize=11)
    plt.title("Visual-Only Model Comparison: Overall Accuracy vs Wav2Lip Recall", fontsize=12, fontweight="bold")
    plt.ylim(0, 100)
    plt.legend(loc="upper left")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    bar_plot = PLOTS_DIR / "model_comparison_bar.png"
    plt.savefig(bar_plot, dpi=200)
    plt.close()

    print("\nPhase 4A Experiments and Analysis Completed Successfully.")

if __name__ == "__main__":
    main()
