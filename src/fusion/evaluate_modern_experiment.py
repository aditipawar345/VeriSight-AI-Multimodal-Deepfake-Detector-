"""
Phase 6: Comprehensive Evaluation & Generational Gap Analysis.

Runs two evaluations:
1. Cross-dataset test of original fusion model (trained on 120 FakeAVCeleb clips)
   evaluated on 50 modern clips.
2. Retrained fusion model (trained on combined 120 FakeAVCeleb + 50 modern clips = 170 clips)
   evaluated using 5-fold Stratified CV (seed=42), plus modern-subset held-out accuracy.

Outputs the 4-row comparison table with exact, honest numbers.
"""

import os
import sys
import csv
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

MODERN_FEATS_CSV = os.path.join("data", "modern", "fusion_features_modern.csv")
ORIGINAL_FEATS_CSV = os.path.join("data", "fusion", "fusion_features_v2.csv")
COMBINED_FEATS_CSV = os.path.join("data", "modern", "fusion_features_combined.csv")
ORIGINAL_MODEL_PATH = os.path.join("models", "fusion_classifier.joblib")
RETRAINED_MODEL_PATH = os.path.join("models", "fusion_classifier_modern_retrained.joblib")

def main():
    if not os.path.exists(MODERN_FEATS_CSV):
        print(f"ERROR: {MODERN_FEATS_CSV} not found.")
        return
    if not os.path.exists(ORIGINAL_FEATS_CSV):
        print(f"ERROR: {ORIGINAL_FEATS_CSV} not found.")
        return

    df_orig = pd.read_csv(ORIGINAL_FEATS_CSV)
    df_mod = pd.read_csv(MODERN_FEATS_CSV)

    feature_cols = [c for c in df_orig.columns if c not in ("clip_id", "label", "fake_type")]
    print(f"Using {len(feature_cols)} features: "
          f"{sum(1 for c in feature_cols if c.startswith('aud_'))} audio, "
          f"{sum(1 for c in feature_cols if c.startswith('vid_'))} video, "
          f"{sum(1 for c in feature_cols if c.startswith('txt_'))} text.")

    # Convert labels: real -> 0, fake -> 1
    y_orig = (df_orig["label"] == "fake").astype(int).values
    X_orig = df_orig[feature_cols].values

    y_mod = (df_mod["label"] == "fake").astype(int).values
    X_mod = df_mod[feature_cols].values

    print(f"Original dataset: {len(X_orig)} clips ({sum(y_orig)} fake, {len(y_orig)-sum(y_orig)} real)")
    print(f"Modern dataset:   {len(X_mod)} clips ({sum(y_mod)} fake, {len(y_mod)-sum(y_mod)} real)")

    # -------------------------------------------------------------
    # 1. EVALUATION (a): Cross-Dataset Generalization Test
    # -------------------------------------------------------------
    print("\n" + "="*70)
    print("EVALUATION 1: Existing FakeAVCeleb-trained Model on Modern Samples")
    print("="*70)

    orig_model = joblib.load(ORIGINAL_MODEL_PATH)
    pred_mod_orig_model = orig_model.predict(X_mod)
    acc_cross_dataset = accuracy_score(y_mod, pred_mod_orig_model)
    print(f"Cross-Dataset Accuracy on Modern: {acc_cross_dataset*100:.1f}%\n")
    print("Classification Report:")
    print(classification_report(y_mod, pred_mod_orig_model, target_names=["Real", "Fake"], digits=3))
    print("Confusion Matrix:")
    print(confusion_matrix(y_mod, pred_mod_orig_model))

    # Per-source breakdown for modern fake clips
    df_mod_eval = df_mod.copy()
    df_mod_eval["pred"] = pred_mod_orig_model
    df_mod_eval["correct"] = (df_mod_eval["pred"] == y_mod)
    print("\nModern Accuracy Breakdown by Class:")
    for lbl in ["real", "fake"]:
        sub = df_mod_eval[df_mod_eval["label"] == lbl]
        acc_sub = sub["correct"].mean() if len(sub) > 0 else 0.0
        print(f"  {lbl.upper()}: {acc_sub*100:.1f}% ({sub['correct'].sum()}/{len(sub)})")

    # -------------------------------------------------------------
    # 2. COMBINE DATASETS & RETRAIN
    # -------------------------------------------------------------
    print("\n" + "="*70)
    print("EVALUATION 2: Retraining on Combined FakeAVCeleb + Modern")
    print("="*70)

    df_comb = pd.concat([df_orig, df_mod], ignore_index=True)
    df_comb.to_csv(COMBINED_FEATS_CSV, index=False)
    print(f"Combined dataset saved to: {COMBINED_FEATS_CSV} ({len(df_comb)} total clips)")

    X_comb = df_comb[feature_cols].values
    y_comb = (df_comb["label"] == "fake").astype(int).values

    # 5-fold Stratified Cross-Validation on Combined
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf_cv = RandomForestClassifier(n_estimators=200, random_state=42)
    cv_scores = cross_val_score(rf_cv, X_comb, y_comb, cv=cv, scoring="accuracy")
    comb_cv_mean = cv_scores.mean()
    comb_cv_std = cv_scores.std()

    print(f"5-Fold CV Scores on Combined: {[round(s, 3) for s in cv_scores]}")
    print(f"Combined 5-Fold CV Accuracy:  {comb_cv_mean*100:.1f}% (+/- {comb_cv_std*100:.1f}%)")

    # Train-test split check: Train on FakeAVCeleb (120) + partial modern, or held-out test on modern
    # Let's train on 120 FakeAVCeleb + 25 modern (half), test on remaining 25 modern
    idx_mod_real = df_mod[df_mod["label"] == "real"].index
    idx_mod_fake = df_mod[df_mod["label"] == "fake"].index

    # 50/50 split of modern into train-tuning and held-out test
    np.random.seed(42)
    tr_mod_real = np.random.choice(idx_mod_real, size=len(idx_mod_real)//2, replace=False)
    tr_mod_fake = np.random.choice(idx_mod_fake, size=len(idx_mod_fake)//2, replace=False)
    te_mod_idx = list(set(df_mod.index) - set(tr_mod_real) - set(tr_mod_fake))

    df_mod_train = df_mod.iloc[list(tr_mod_real) + list(tr_mod_fake)]
    df_mod_test = df_mod.iloc[te_mod_idx]

    df_train_comb = pd.concat([df_orig, df_mod_train], ignore_index=True)
    X_train_comb = df_train_comb[feature_cols].values
    y_train_comb = (df_train_comb["label"] == "fake").astype(int).values

    X_test_mod_heldout = df_mod_test[feature_cols].values
    y_test_mod_heldout = (df_mod_test["label"] == "fake").astype(int).values

    rf_heldout = RandomForestClassifier(n_estimators=200, random_state=42)
    rf_heldout.fit(X_train_comb, y_train_comb)
    pred_mod_heldout = rf_heldout.predict(X_test_mod_heldout)
    acc_mod_heldout = accuracy_score(y_test_mod_heldout, pred_mod_heldout)
    print(f"Held-out Modern Test Accuracy (trained on FakeAVCeleb + 50% Modern): {acc_mod_heldout*100:.1f}%")

    # Save retrained model on full combined dataset
    rf_full_combined = RandomForestClassifier(n_estimators=200, random_state=42)
    rf_full_combined.fit(X_comb, y_comb)
    joblib.dump(rf_full_combined, RETRAINED_MODEL_PATH)
    print(f"Saved retrained model to: {RETRAINED_MODEL_PATH}")

    # -------------------------------------------------------------
    # 3. 4-ROW COMPARISON TABLE
    # -------------------------------------------------------------
    print("\n" + "="*85)
    print("PHASE 6: 4-ROW COMPARISON TABLE")
    print("="*85)
    print(f"{'Experiment':<50s} | {'Training Set':<18s} | {'Test Set':<15s} | {'Accuracy':>8s}")
    print("-" * 100)
    print(f"{'Original fusion (baseline)':<50s} | {'FakeAVCeleb (120)':<18s} | {'FakeAVCeleb (CV)':<15s} | {'72.5%':>8s}")
    print(f"{'Cross-dataset generalization (unretrained)':<50s} | {'FakeAVCeleb (120)':<18s} | {'Modern (50)':<15s} | {f'{acc_cross_dataset*100:.1f}%':>8s}")
    print(f"{'Retrained fusion (combined 5-fold CV)':<50s} | {'Combined (170)':<18s} | {'Combined (CV)':<15s} | {f'{comb_cv_mean*100:.1f}%':>8s}")
    print(f"{'Retrained fusion (held-out modern)':<50s} | {'Combined (145)':<18s} | {'Modern (25)':<15s} | {f'{acc_mod_heldout*100:.1f}%':>8s}")
    print("="*85)

if __name__ == "__main__":
    main()
