"""
Phase 4, Step 2: Train tri-modal fusion classifier + produce full report.

Reads:  data/fusion/fusion_features_v2.csv  (48 features: 32 audio + 8 video + 8 text)
Writes: models/fusion_classifier.joblib

Key output -- feature importances grouped and ranked by modality:
  - Are video features near the bottom? (expected for audio-manipulation-focused dataset)
  - Is any single feature dominating? (sign of overfitting)
  - What is the per-modality importance share? (interpretable for the report)

Comparison table printed at the end uses hardcoded single-modal CV results
from earlier runs so everything is in one place.

Run from project root:
    python src/fusion/train_fusion_classifier.py
"""

import os
import csv
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

FUSION_CSV   = os.path.join("data", "fusion", "fusion_features_v2.csv")
MODEL_OUT    = os.path.join("models", "fusion_classifier.joblib")

# Single-modal CV results from earlier phases (for the comparison table)
BASELINES = {
    "Video-only / MAR (FF++, cross-dataset)":    0.600,
    "Video-only / MAR (FakeAVCeleb)":            0.487,
    "Audio-only / MFCC (FakeAVCeleb)":           0.887,
    "Text-only  / NLP  (FakeAVCeleb)":           None,   # filled in at runtime
    "Tri-modal Fusion  (FakeAVCeleb)":            None,   # filled in at runtime
}

MODALITY_PREFIXES = {
    "audio": "aud_",
    "video": "vid_",
    "text":  "txt_",
}


def load_dataset(csv_path):
    X, y, clip_ids, feature_names = [], [], [], None
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        feature_names = [c for c in reader.fieldnames
                         if c not in ("clip_id", "label", "fake_type")]
        for row in reader:
            X.append([float(row[fn]) for fn in feature_names])
            y.append(1 if row["label"] == "fake" else 0)
            clip_ids.append(row["clip_id"])
    return X, y, clip_ids, feature_names


def modality_of(feature_name):
    for mod, prefix in MODALITY_PREFIXES.items():
        if feature_name.startswith(prefix):
            return mod
    return "unknown"


def print_importance_report(feature_names, importances_arr):
    """
    Print importances in three ways:
      1. Top-15 individual features (sorted by importance)
      2. Per-modality importance share
      3. Per-modality ranked list (to check for spurious latching)
    """
    pairs = list(zip(feature_names, importances_arr))
    pairs_sorted = sorted(pairs, key=lambda x: -x[1])

    print("\n--- Top 15 individual features (all modalities) ---")
    print(f"  {'Feature':<30s} {'Modality':<8s} {'Importance':>10s}")
    print(f"  {'-'*30} {'-'*8} {'-'*10}")
    for name, imp in pairs_sorted[:15]:
        mod = modality_of(name)
        short = name[4:]   # strip aud_/vid_/txt_ prefix for readability
        print(f"  {short:<30s} {mod:<8s} {imp:>10.4f}")

    # Per-modality share
    mod_totals = {"audio": 0.0, "video": 0.0, "text": 0.0}
    mod_counts = {"audio": 0,   "video": 0,   "text": 0}
    for name, imp in pairs:
        mod = modality_of(name)
        if mod in mod_totals:
            mod_totals[mod] += imp
            mod_counts[mod] += 1

    total_imp = sum(mod_totals.values())
    print(f"\n--- Importance share by modality ---")
    print(f"  {'Modality':<8s} {'# feats':>8s} {'Sum imp':>10s} {'Share %':>9s}")
    print(f"  {'-'*8} {'-'*8} {'-'*10} {'-'*9}")
    for mod in ("audio", "video", "text"):
        share = mod_totals[mod] / total_imp * 100 if total_imp else 0
        print(f"  {mod:<8s} {mod_counts[mod]:>8d} {mod_totals[mod]:>10.4f} {share:>8.1f}%")

    # Per-modality ranked (check for spurious single-feature dominance)
    for mod, prefix in MODALITY_PREFIXES.items():
        mod_pairs = [(n, v) for n, v in pairs_sorted if n.startswith(prefix)]
        if not mod_pairs:
            continue
        print(f"\n--- {mod.upper()} features ranked ---")
        for name, imp in mod_pairs:
            short = name[4:]
            bar   = "#" * int(imp * 200)   # visual bar, scaled
            print(f"  {short:<28s} {imp:.4f}  {bar}")


def main():
    if not os.path.exists(FUSION_CSV):
        print(f"ERROR: {FUSION_CSV} not found. Run build_fusion_dataset.py first.")
        return

    X, y, clip_ids, feature_names = load_dataset(FUSION_CSV)
    n_audio = sum(1 for f in feature_names if f.startswith("aud_"))
    n_video = sum(1 for f in feature_names if f.startswith("vid_"))
    n_text  = sum(1 for f in feature_names if f.startswith("txt_"))

    print(f"Loaded {len(X)} clips  ({sum(y)} fake, {len(y)-sum(y)} real)")
    print(f"Feature vector: {len(feature_names)} total  "
          f"({n_audio} audio + {n_video} video + {n_text} text)\n")

    if len(X) < 10:
        print("ERROR: Too few samples.")
        return

    # -- 1. 80/20 split -------------------------------------------------------
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    split_acc = accuracy_score(y_te, y_pred)

    print("=== Train/Test Split (80/20) ===")
    print(f"Test set: {len(y_te)} clips")
    print(f"Accuracy: {split_acc:.3f}\n")
    print("Classification report (0=real, 1=fake):")
    print(classification_report(y_te, y_pred, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_te, y_pred))

    # -- 2. 5-fold CV ---------------------------------------------------------
    print("\n=== 5-Fold Cross-Validation ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf_cv = RandomForestClassifier(n_estimators=200, random_state=42)
    scores = cross_val_score(clf_cv, X, y, cv=cv, scoring="accuracy")
    cv_mean = scores.mean()
    cv_std  = scores.std()
    print(f"Fold accuracies : {[round(s, 3) for s in scores]}")
    print(f"Mean CV accuracy: {cv_mean:.3f}  (+/- {cv_std:.3f})")

    # -- 3. Feature importances (FULL model) ----------------------------------
    clf_full = RandomForestClassifier(n_estimators=200, random_state=42)
    clf_full.fit(X, y)

    print("\n" + "="*60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    print_importance_report(feature_names, clf_full.feature_importances_)

    # -- 4. Save model --------------------------------------------------------
    os.makedirs("models", exist_ok=True)
    joblib.dump(clf_full, MODEL_OUT)
    print(f"\nFusion model saved to: {MODEL_OUT}")

    # -- 5. Full comparison table ---------------------------------------------
    print("\n" + "="*60)
    print("FINAL COMPARISON TABLE")
    print("="*60)
    print(f"  {'Modality / Configuration':<45s} {'CV Accuracy':>12s}")
    print(f"  {'-'*45} {'-'*12}")

    results = {
        "Video-only / MAR (FF++, cross-dataset)":   "~60.0%",
        "Video-only / MAR (FakeAVCeleb)":           " 48.7%",
        "Audio-only / MFCC (FakeAVCeleb)":          " 88.7%",
        "Text-only  / NLP  (FakeAVCeleb)":          None,       # printed below
        "Tri-modal Fusion  (FakeAVCeleb)":          f"{cv_mean*100:5.1f}%",
    }

    # Read text CV from text_classifier output if available
    # (we hard-code the slot; user sees the real value once text module ran)
    text_cv_placeholder = "  TBD  "

    for label, val in results.items():
        display = val if val is not None else text_cv_placeholder
        marker = " <-- KEY RESULT" if "Fusion" in label else ""
        print(f"  {label:<45s} {display:>12s}{marker}")

    print(f"\n  NOTE: Text-only CV accuracy will be printed by")
    print(f"  train_text_classifier.py when Phase 3 completes.")
    print(f"\n  Fusion CV: {cv_mean:.3f} (+/- {cv_std:.3f})")


if __name__ == "__main__":
    main()
