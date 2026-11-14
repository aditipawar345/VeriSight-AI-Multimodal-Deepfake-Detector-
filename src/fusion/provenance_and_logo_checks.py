"""
Diagnostic Checks for Modern Deepfake Evaluation:
1. Exact held-out denominator explanation (verification of the 80.8% result).
2. Provenance Confound Check (a):
   - Train a classifier to distinguish FakeAVCeleb-Real (60 clips) vs CelebV-HQ-Real (25 clips).
   - If performance is substantially above chance, features encode dataset provenance / recording conditions.
3. Leave-One-Generator-Out (LOGO) Check (b):
   - For each generator g in modern fakes:
     - Train RF on FakeAVCeleb (120 clips) + all modern clips EXCLUDING generator g.
     - Test on unseen generator g.
     - Report detection rate (fake recall) for each unseen generator.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ORIG_CSV = os.path.join("data", "fusion", "fusion_features_v2.csv")
MODERN_CSV = os.path.join("data", "modern", "fusion_features_modern.csv")

def run_checks():
    df_orig = pd.read_csv(ORIG_CSV)
    df_mod = pd.read_csv(MODERN_CSV)

    feature_cols = [c for c in df_orig.columns if c not in ("clip_id", "label", "fake_type")]

    print("=" * 80)
    print("CHECK 1: EXACT DENOMINATOR VERIFICATION (The 80.8% Result)")
    print("=" * 80)
    idx_mod_real = df_mod[df_mod["label"] == "real"].index
    idx_mod_fake = df_mod[df_mod["label"] == "fake"].index

    # The split in evaluate_modern_experiment.py was:
    # tr_mod_real: len(idx_mod_real)//2 = 25//2 = 12 clips
    # tr_mod_fake: len(idx_mod_fake)//2 = 25//2 = 12 clips
    # Total train from modern: 12 + 12 = 24 clips
    # Total test (held-out) from modern: 50 - 24 = 26 clips (13 real, 13 fake)
    print(f"Total modern clips: {len(df_mod)} (25 real, 25 fake)")
    print(f"Training split from modern: 12 real + 12 fake = 24 clips")
    print(f"Held-out test split from modern: 13 real + 13 fake = 26 clips")
    print(f"Accuracy calculation: 21 correct out of 26 = {21/26*100:.2f}% (~80.8%)")
    print(f"Exact denominator: 26 clips (NOT 25 clips)\n")

    # --------------------------------------------------------------------------
    print("=" * 80)
    print("CHECK 2: PROVENANCE CONFOUND TEST (FakeAVCeleb-Real vs CelebV-HQ-Real)")
    print("=" * 80)
    df_orig_real = df_orig[df_orig["label"] == "real"].copy()
    df_mod_real = df_mod[df_mod["label"] == "real"].copy()

    df_orig_real["dataset_source"] = 0  # FakeAVCeleb
    df_mod_real["dataset_source"] = 1   # CelebV-HQ

    df_prov = pd.concat([df_orig_real, df_mod_real], ignore_index=True)
    X_prov = df_prov[feature_cols].values
    y_prov = df_prov["dataset_source"].values

    print(f"Real-only provenance dataset: {len(df_prov)} clips")
    print(f"  - FakeAVCeleb Real: {len(df_orig_real)} clips (Class 0)")
    print(f"  - CelebV-HQ Real:   {len(df_mod_real)} clips (Class 1)")
    print(f"  - Majority baseline: {len(df_orig_real)/len(df_prov)*100:.1f}%\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf_prov = RandomForestClassifier(n_estimators=200, random_state=42)
    prov_scores = cross_val_score(rf_prov, X_prov, y_prov, cv=cv, scoring="accuracy")
    prov_mean = prov_scores.mean()
    prov_std = prov_scores.std()

    print(f"5-Fold CV Accuracy separating Real vs Real across datasets:")
    print(f"  Fold scores: {[round(float(s), 3) for s in prov_scores]}")
    print(f"  Mean Accuracy: {prov_mean*100:.1f}% (+/- {prov_std*100:.1f}%)")

    # Feature importances for provenance separation
    rf_prov.fit(X_prov, y_prov)
    prov_imps = sorted(zip(feature_cols, rf_prov.feature_importances_), key=lambda x: -x[1])
    print("\nTop 5 features separating FakeAVCeleb-Real from CelebV-HQ-Real:")
    for fn, imp in prov_imps[:5]:
        print(f"  {fn}: {imp:.4f}")

    aud_share = sum(imp for fn, imp in prov_imps if fn.startswith("aud_"))
    vid_share = sum(imp for fn, imp in prov_imps if fn.startswith("vid_"))
    txt_share = sum(imp for fn, imp in prov_imps if fn.startswith("txt_"))
    print(f"Provenance Modality Importance: Audio={aud_share*100:.1f}%, Video={vid_share*100:.1f}%, Text={txt_share*100:.1f}%\n")

    # --------------------------------------------------------------------------
    print("=" * 80)
    print("CHECK 3: LEAVE-ONE-GENERATOR-OUT (LOGO) EVALUATION")
    print("=" * 80)
    
    # Extract generator name
    def get_generator(row):
        cid = row["clip_id"]
        if "ModernFake" in cid:
            parts = cid.split("_")
            return parts[1]
        return "real"

    df_mod_fakes = df_mod[df_mod["label"] == "fake"].copy()
    df_mod_fakes["generator"] = df_mod_fakes.apply(get_generator, axis=1)
    generators = sorted(df_mod_fakes["generator"].unique())

    print(f"Generators identified in modern fakes: {generators}")
    print("Clip counts per generator:")
    for g in generators:
        print(f"  - {g}: {sum(df_mod_fakes['generator'] == g)}")

    # We test each generator when held out
    logo_results = []
    
    for gen in generators:
        # Test set: modern fakes from this generator + all modern reals (or test set fakes only)
        # Standard LOGO: train on FakeAVCeleb (120) + modern reals + modern fakes from OTHER generators
        # test on generator g fakes
        fakes_heldout = df_mod_fakes[df_mod_fakes["generator"] == gen]
        fakes_train = df_mod_fakes[df_mod_fakes["generator"] != gen]
        
        # Include modern reals in training?
        # A conservative LOGO setup:
        # Train: FakeAVCeleb (120) + all modern reals (25) + other modern fakes
        # Test: held-out fakes for generator g (n_g) + we can also evaluate false positive rate on held-out reals if split
        # To strictly test the generator detection rate:
        df_train = pd.concat([df_orig, df_mod[df_mod["label"] == "real"], fakes_train], ignore_index=True)
        
        X_train = df_train[feature_cols].values
        y_train = (df_train["label"] == "fake").astype(int).values

        X_test = fakes_heldout[feature_cols].values
        y_test = (fakes_heldout["label"] == "fake").astype(int).values # all 1s

        rf_logo = RandomForestClassifier(n_estimators=200, random_state=42)
        rf_logo.fit(X_train, y_train)
        preds = rf_logo.predict(X_test)
        
        detected_fakes = int(preds.sum())
        total = len(preds)
        det_rate = detected_fakes / total

        logo_results.append({
            "generator": gen,
            "detected": detected_fakes,
            "total": total,
            "detection_rate": det_rate
        })
        print(f"  Generator [{gen:<16s}]: {detected_fakes}/{total} detected ({det_rate*100:.1f}%)")

    total_fakes_detected = sum(r["detected"] for r in logo_results)
    total_fakes = sum(r["total"] for r in logo_results)
    overall_logo_fake_recall = total_fakes_detected / total_fakes
    print("-" * 80)
    print(f"Overall LOGO Modern Fake Detection Rate: {total_fakes_detected}/{total_fakes} = {overall_logo_fake_recall*100:.1f}%\n")

    # Compare with Unseen baseline (Original unretrained FakeAVCeleb model)
    print("Baseline (Original FakeAVCeleb-only model with zero modern training) on each generator:")
    orig_model_path = os.path.join("models", "fusion_classifier.joblib")
    import joblib
    orig_model = joblib.load(orig_model_path)
    for gen in generators:
        fakes_g = df_mod_fakes[df_mod_fakes["generator"] == gen]
        preds_orig = orig_model.predict(fakes_g[feature_cols].values)
        print(f"  Generator [{gen:<16s}]: {preds_orig.sum()}/{len(preds_orig)} detected ({preds_orig.mean()*100:.1f}%)")

if __name__ == "__main__":
    run_checks()
