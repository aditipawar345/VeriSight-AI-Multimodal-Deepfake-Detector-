"""
VeriSight AI – Phase 4B: Unimodal Baselines & Out-Of-Fold Generation
Evaluates Visual Config C, Audio, Text, and SyncNet using 5-fold GroupKFold.
Generates:
  - modality_baseline_comparison.csv
  - oof_predictions.csv
  - fold_assignment_manifest.csv
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path("C:/deepfake-detector")
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import json
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, brier_score_loss
)
from experiments.phase4a2_validation.evaluate_and_analyze import FEATS_CONFIG_C

EXP_DIR = PROJECT_ROOT / "experiments" / "phase4b_fusion"
DEV_CSV = EXP_DIR / "dev_features_merged.csv"

def compute_ece(y_true, y_prob, n_bins=5):
    """Computes Expected Calibration Error across equal-width bins."""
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

def get_category(source: str) -> str:
    if source in ["real", "CelebV-HQ (TalkingHead)"]:
        return "Authentic Video"
    if source == "audio_fake":
        return "Audio Swap / Fake Audio"
    if source == "video_fake":
        return "Wav2Lip / Video Fake"
    if "TalkingHeadBench" in str(source):
        return "TalkingHeadBench (AI Avatar)"
    return "Other"

def main():
    print("=" * 80)
    print("VeriSight AI – Phase 4B: Running Unimodal Baselines & OOF Prediction")
    print("=" * 80)

    df = pd.read_csv(DEV_CSV)
    y = (df["label"] == "fake").astype(int).values
    groups = df["cluster_id"].values

    # Feature definitions
    vid_cols = FEATS_CONFIG_C
    aud_cols = [c for c in df.columns if c.startswith("aud_")]
    txt_cols = [c for c in df.columns if c.startswith("txt_")]
    sync_cols = ["sync_confidence", "sync_offset_frames"]

    print(f"Dataset Size: {len(df)} samples")
    print(f"Features: Visual={len(vid_cols)}, Audio={len(aud_cols)}, Text={len(txt_cols)}, SyncNet={len(sync_cols)}")

    # 5-fold GroupKFold
    gkf = GroupKFold(n_splits=5)
    fold_assignments = np.zeros(len(df), dtype=int)

    oof_probs = {
        "Visual (Config C)": np.zeros(len(df)),
        "Audio": np.zeros(len(df)),
        "Text": np.zeros(len(df)),
        "SyncNet": np.zeros(len(df))
    }

    rf_params = {
        "n_estimators": 200, "max_depth": 5, "min_samples_leaf": 4,
        "min_samples_split": 8, "max_features": "sqrt", "class_weight": "balanced",
        "random_state": 42
    }

    # Store trained fold models for introspection
    fold_models = {k: [] for k in oof_probs.keys()}

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(df, y, groups=groups)):
        fold_assignments[val_idx] = fold_idx + 1
        
        # 1. Visual
        clf_v = RandomForestClassifier(**rf_params).fit(df.loc[train_idx, vid_cols].values, y[train_idx])
        oof_probs["Visual (Config C)"][val_idx] = clf_v.predict_proba(df.loc[val_idx, vid_cols].values)[:, 1]
        fold_models["Visual (Config C)"].append(clf_v)

        # 2. Audio
        clf_a = RandomForestClassifier(**rf_params).fit(df.loc[train_idx, aud_cols].values, y[train_idx])
        oof_probs["Audio"][val_idx] = clf_a.predict_proba(df.loc[val_idx, aud_cols].values)[:, 1]
        fold_models["Audio"].append(clf_a)

        # 3. Text
        clf_t = RandomForestClassifier(**rf_params).fit(df.loc[train_idx, txt_cols].values, y[train_idx])
        oof_probs["Text"][val_idx] = clf_t.predict_proba(df.loc[val_idx, txt_cols].values)[:, 1]
        fold_models["Text"].append(clf_t)

        # 4. SyncNet
        clf_s = RandomForestClassifier(**rf_params).fit(df.loc[train_idx, sync_cols].values, y[train_idx])
        oof_probs["SyncNet"][val_idx] = clf_s.predict_proba(df.loc[val_idx, sync_cols].values)[:, 1]
        fold_models["SyncNet"].append(clf_s)

    # 1. Save fold_assignment_manifest.csv
    manifest_df = pd.DataFrame({
        "clip_id": df["clip_id"],
        "cluster_id": df["cluster_id"],
        "assigned_validation_fold": fold_assignments,
        "label": df["label"],
        "target_class": y,
        "source": df["source"],
        "category": df["source"].apply(get_category)
    })
    manifest_path = EXP_DIR / "fold_assignment_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    print(f"Saved fold assignment manifest to: {manifest_path}")

    # 2. Save oof_predictions.csv
    oof_df = pd.DataFrame({
        "clip_id": df["clip_id"],
        "cluster_id": df["cluster_id"],
        "val_fold": fold_assignments,
        "label": df["label"],
        "y_true": y,
        "source": df["source"],
        "category": df["source"].apply(get_category),
        "prob_vis": oof_probs["Visual (Config C)"],
        "pred_vis": (oof_probs["Visual (Config C)"] >= 0.5).astype(int),
        "prob_aud": oof_probs["Audio"],
        "pred_aud": (oof_probs["Audio"] >= 0.5).astype(int),
        "prob_txt": oof_probs["Text"],
        "pred_txt": (oof_probs["Text"] >= 0.5).astype(int),
        "prob_sync": oof_probs["SyncNet"],
        "pred_sync": (oof_probs["SyncNet"] >= 0.5).astype(int)
    })
    oof_path = EXP_DIR / "oof_predictions.csv"
    oof_df.to_csv(oof_path, index=False)
    print(f"Saved out-of-fold predictions to: {oof_path}")

    # 3. Calculate metrics and save modality_baseline_comparison.csv
    results = []
    feat_counts = {
        "Visual (Config C)": len(vid_cols),
        "Audio": len(aud_cols),
        "Text": len(txt_cols),
        "SyncNet": len(sync_cols)
    }

    for name, probs in oof_probs.items():
        preds = (probs >= 0.5).astype(int)
        acc = accuracy_score(y, preds)
        bacc = balanced_accuracy_score(y, preds)
        prec = precision_score(y, preds, zero_division=0)
        rec = recall_score(y, preds)
        tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
        spec = tn / (tn + fp)
        fpr = fp / (tn + fp)
        fnr = fn / (tp + fn)
        f1 = f1_score(y, preds)
        auc = roc_auc_score(y, probs)
        brier = brier_score_loss(y, probs)
        ece = compute_ece(y, probs)

        results.append({
            "Modality": name,
            "Feature_Count": feat_counts[name],
            "Accuracy": round(acc, 4),
            "Balanced_Accuracy": round(bacc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "Specificity": round(spec, 4),
            "F1_Score": round(f1, 4),
            "ROC_AUC": round(auc, 4),
            "FPR": round(fpr, 4),
            "FNR": round(fnr, 4),
            "Brier_Score": round(brier, 4),
            "ECE": round(ece, 4),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)
        })

    res_df = pd.DataFrame(results)
    res_path = EXP_DIR / "modality_baseline_comparison.csv"
    res_df.to_csv(res_path, index=False)
    print(f"Saved modality baseline comparison to: {res_path}")

    print("\n--- Summary of Modality Baselines ---")
    print(res_df[["Modality", "Feature_Count", "Accuracy", "Balanced_Accuracy", "Recall", "Specificity", "F1_Score", "ROC_AUC", "Brier_Score", "ECE"]].to_string(index=False))

if __name__ == "__main__":
    main()
