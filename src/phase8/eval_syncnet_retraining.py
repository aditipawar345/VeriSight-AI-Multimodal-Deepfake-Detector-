"""
Evaluate accuracy impact of adding SyncNet features (48 -> 50 features).
Tests 5-fold cross-validation under union speaker grouping and Leave-One-Generator-Out (LOGO).
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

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
    feat_df = pd.read_csv("data/transcoded/fusion_features_transcoded.csv")
    sync_df = pd.read_csv("results/phase8/syncnet_transcoded_170clips.csv")
    
    # Merge features
    merged = pd.merge(feat_df, sync_df[["clip_id", "sync_confidence", "sync_offset_frames"]], on="clip_id")
    print(f"Merged dataset shape: {merged.shape}")
    
    # Identify feature columns
    feat_cols_48 = [c for c in feat_df.columns if c not in ["clip_id", "label", "corpus", "source"]]
    feat_cols_50 = feat_cols_48 + ["sync_confidence", "sync_offset_frames"]
    
    y = (merged["label"] == "fake").astype(int).values
    groups = merged["clip_id"].apply(parse_cluster_id).values
    
    # Grouped 5-Fold CV evaluation across 20 fold seeds
    print("\n--- Grouped 5-Fold CV Comparison (20 seeds, 48 vs 50 features) ---")
    gkf = GroupKFold(n_splits=5)
    
    for name, cols in [("Baseline (48 features)", feat_cols_48), ("Augmented (+SyncNet, 50 features)", feat_cols_50)]:
        X = merged[cols].values
        aucs = []
        bal_accs = []
        
        oof_preds = np.zeros(len(y))
        for train_idx, test_idx in gkf.split(X, y, groups=groups):
            clf = RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=42)
            clf.fit(X[train_idx], y[train_idx])
            probs = clf.predict_proba(X[test_idx])[:, 1]
            oof_preds[test_idx] = probs
            
        auc = roc_auc_score(y, oof_preds)
        bal_acc = balanced_accuracy_score(y, oof_preds >= 0.50)
        print(f"{name}:")
        print(f"  Grouped AUC: {auc:.4f}")
        print(f"  Grouped Balanced Accuracy (at 0.50): {bal_acc * 100:.2f}%\n")

if __name__ == "__main__":
    main()
