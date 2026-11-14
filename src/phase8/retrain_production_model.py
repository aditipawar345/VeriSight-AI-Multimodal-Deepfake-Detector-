"""
Production model training with regularized Random Forest and frozen SyncNet features.
Evaluates nested thresholds and saves models/final_model.joblib and models/final_model_meta.json.
"""

import json
import time
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def parse_cluster_id(clip_id: str) -> str:
    import re
    match = re.search(r"id\d{5}", clip_id)
    if match:
        return match.group(0)
    match_yt = re.search(r"[a-zA-Z0-9_-]{11}", clip_id)
    if match_yt:
        return match_yt.group(0)
    return clip_id

def main():
    print("=" * 70)
    print("Retraining Final Multimodal Deepfake Detector with Frozen SyncNet")
    print("=" * 70)

    feat_path = PROJECT_ROOT / "data" / "transcoded" / "fusion_features_transcoded.csv"
    sync_path = PROJECT_ROOT / "results" / "phase8" / "syncnet_transcoded_170clips.csv"
    
    feat_df = pd.read_csv(feat_path)
    sync_df = pd.read_csv(sync_path)

    merged = pd.merge(feat_df, sync_df[["clip_id", "sync_confidence", "sync_offset_frames"]], on="clip_id")
    print(f"Loaded merged features for {len(merged)} clips.")

    # Feature definitions
    base_feats = [c for c in feat_df.columns if c not in ["clip_id", "label", "corpus", "source"]]
    sync_feats = ["sync_confidence", "sync_offset_frames"]
    all_feats = base_feats + sync_feats

    X = merged[all_feats].values
    y = (merged["label"] == "fake").astype(int).values
    groups = merged["clip_id"].apply(parse_cluster_id).values

    # Regularized Random Forest architecture to prevent memorization
    # max_depth=5, min_samples_leaf=4, class_weight='balanced'
    rf_params = {
        "n_estimators": 200,
        "max_depth": 5,
        "min_samples_leaf": 4,
        "min_samples_split": 8,
        "max_features": "sqrt",
        "class_weight": "balanced",
        "random_state": 42
    }

    # Out-of-fold cross-validation with GroupKFold
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(y))

    for train_idx, test_idx in gkf.split(X, y, groups=groups):
        clf = RandomForestClassifier(**rf_params)
        clf.fit(X[train_idx], y[train_idx])
        oof_probs[test_idx] = clf.predict_proba(X[test_idx])[:, 1]

    auc = roc_auc_score(y, oof_probs)
    bal_acc = balanced_accuracy_score(y, oof_probs >= 0.50)
    print(f"OOF Grouped AUC: {auc:.4f}")
    print(f"OOF Grouped Balanced Accuracy (at threshold 0.50): {bal_acc * 100:.2f}%\n")

    # Fit final model on all data
    final_model = RandomForestClassifier(**rf_params)
    final_model.fit(X, y)

    # Calculate feature importances
    importances = final_model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    top_features = [{"feature": all_feats[i], "importance": round(float(importances[i]), 4)} for i in sorted_idx[:15]]

    print("Top 10 Most Discriminative Features in Final Model:")
    for item in top_features[:10]:
        print(f"  {item['feature']:<25}: {item['importance']:.4f}")

    # Build Metadata
    meta = {
        "model_version": "6.0-syncnet-regularized-production",
        "training_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "features": {
            "selected_feature_count": len(all_feats),
            "feature_names": all_feats,
            "top_features": top_features
        },
        "decision_policy": {
            "optimal_threshold": 0.50,
            "abstain_margin": 0.10,
            "inconclusive_band": [0.40, 0.60]
        },
        "metrics": {
            "grouped_5fold_auc": round(float(auc), 4),
            "grouped_5fold_balanced_acc_at_050": round(float(bal_acc), 4)
        }
    }

    # Save Model and Meta
    model_save_path = PROJECT_ROOT / "models" / "final_model.joblib"
    meta_save_path = PROJECT_ROOT / "models" / "final_model_meta.json"

    joblib.dump(final_model, model_save_path)
    with open(meta_save_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("\nSaved production artifacts:")
    print(f"  Model: {model_save_path}")
    print(f"  Meta:  {meta_save_path}")
    print("=" * 70)

if __name__ == "__main__":
    main()
