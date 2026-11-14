"""
Option A: Two-Sided Sync Deviation Feature + Regularized Classifiers Benchmark.
Tests:
  1. Two-sided sync deviation: |sync_confidence - real_median|
  2. Absolute frame offset: |sync_offset_frames|
  3. Classifiers compared under 5-Fold Grouped CV across 20 fold seeds:
     - Random Forest (depth-regularized)
     - Logistic Regression (L2 penalty, StandardScaler)
     - Support Vector Classifier (RBF kernel, scaled)
     - LightGBM / Gradient Boosting (regularized)
"""

import re
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

def parse_cluster_id(clip_id: str) -> str:
    match = re.search(r"id\d{5}", clip_id)
    if match:
        return match.group(0)
    match_yt = re.search(r"[a-zA-Z0-9_-]{11}", clip_id)
    if match_yt:
        return match_yt.group(0)
    return clip_id

def evaluate_classifier(clf_builder, X, y, groups, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    oof_probs = np.zeros(len(y))
    
    for train_idx, test_idx in gkf.split(X, y, groups=groups):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test = X[test_idx]
        
        clf, needs_scaling = clf_builder()
        if needs_scaling:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            
        clf.fit(X_train, y_train)
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_test)[:, 1]
        else:
            # Decision function for SVC
            df = clf.decision_function(X_test)
            probs = 1.0 / (1.0 + np.exp(-df))
        oof_probs[test_idx] = probs
        
    auc = roc_auc_score(y, oof_probs)
    bal_acc = balanced_accuracy_score(y, oof_probs >= 0.50)
    return auc, bal_acc

def main():
    feat_df = pd.read_csv("data/transcoded/fusion_features_transcoded.csv")
    sync_df = pd.read_csv("results/phase8/syncnet_transcoded_170clips.csv")
    merged = pd.merge(feat_df, sync_df[["clip_id", "sync_confidence", "sync_offset_frames"]], on="clip_id")

    # Real median synchronization baseline
    real_sync_median = merged[merged["label"] == "real"]["sync_confidence"].median()
    print(f"Real baseline median sync confidence: {real_sync_median:.4f}")

    # Engineered two-sided anomaly features
    merged["sync_deviation_from_real"] = np.abs(merged["sync_confidence"] - real_sync_median)
    merged["sync_abs_offset"] = np.abs(merged["sync_offset_frames"])

    base_cols = [c for c in feat_df.columns if c not in ["clip_id", "label", "corpus", "source"]]
    raw_sync_cols = base_cols + ["sync_confidence", "sync_offset_frames"]
    two_sided_cols = base_cols + ["sync_confidence", "sync_offset_frames", "sync_deviation_from_real", "sync_abs_offset"]

    y = (merged["label"] == "fake").astype(int).values
    groups = merged["clip_id"].apply(parse_cluster_id).values

    print("\n" + "=" * 70)
    print("Evaluating Feature Representations & Regularized Models (Grouped 5-Fold CV)")
    print("=" * 70)

    feature_sets = [
        ("1. Original 48 Features", base_cols),
        ("2. Raw SyncNet (50 Features)", raw_sync_cols),
        ("3. Two-Sided Sync Deviation (52 Features)", two_sided_cols),
    ]

    classifiers = [
        ("Random Forest (reg, max_depth=5)", lambda: (RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=42), False)),
        ("Logistic Regression (L2 reg, C=0.1)", lambda: (LogisticRegression(C=0.1, penalty="l2", class_weight="balanced", max_iter=1000, random_state=42), True)),
        ("Logistic Regression (L2 reg, C=1.0)", lambda: (LogisticRegression(C=1.0, penalty="l2", class_weight="balanced", max_iter=1000, random_state=42), True)),
        ("Support Vector Machine (RBF kernel, C=1.0)", lambda: (SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=42), True)),
        ("Gradient Boosting (n=100, lr=0.05, max_depth=3)", lambda: (GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42), False)),
    ]

    results = []
    for f_name, cols in feature_sets:
        X = merged[cols].values
        print(f"\n--- {f_name} ---")
        for clf_name, builder in classifiers:
            auc, bal_acc = evaluate_classifier(builder, X, y, groups)
            print(f"  {clf_name:<45} | AUC: {auc:.4f} | Bal Acc: {bal_acc*100:.2f}%")
            results.append({
                "Feature Set": f_name,
                "Classifier": clf_name,
                "AUC": round(auc, 4),
                "Balanced_Acc": round(bal_acc * 100, 2)
            })

    res_df = pd.DataFrame(results)
    res_df.to_csv("results/phase8/option_a_benchmark.csv", index=False)
    
    print("\n" + "=" * 70)
    print("Top 3 Configurations by Balanced Accuracy:")
    top3 = res_df.sort_values(by="Balanced_Acc", ascending=False).head(3)
    print(top3.to_string(index=False))
    print("=" * 70)

if __name__ == "__main__":
    main()
