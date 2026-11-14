"""
Phase 2, Step 2: Train a Real/Fake video classifier on FakeAVCeleb lip features.

Uses the exact same 8-feature summary vector and build logic as
src/video/train_classifier.py (imported directly), but reads from
data/features_av/av_features_manifest.csv instead of the FF++ manifest.

Comparing this result against the FF++ video-only baseline (~60%) tells
us how much dataset difficulty (FakeAVCeleb vs FF++) explains any difference,
and sets the video-only baseline for the tri-modal fusion comparison.

Run from project root:
    python src/video/train_video_av_classifier.py
"""

import os
import sys
import csv
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Reuse the feature-building functions from train_classifier.py unchanged
sys.path.insert(0, os.path.abspath("."))
from src.video.train_classifier import (
    build_feature_vector,
    FEATURE_NAMES,
)

AV_FEAT_MANIFEST = os.path.join("data", "features_av", "av_features_manifest.csv")
VIDEO_FEATURES_OUT = os.path.join("data", "features_av", "video_features.csv")
MODEL_OUT = os.path.join("models", "video_av_classifier.joblib")


def main():
    if not os.path.exists(AV_FEAT_MANIFEST):
        print(f"ERROR: {AV_FEAT_MANIFEST} not found. Run extract_features_av.py first.")
        return

    with open(AV_FEAT_MANIFEST, newline="", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))

    print(f"Building feature vectors for {len(manifest_rows)} clips...")

    X, y, clip_ids = [], [], []
    skipped = []
    csv_out_rows = []

    for row in manifest_rows:
        clip_id     = row["clip_id"]
        feature_csv = row["feature_csv"]
        label_str   = row["label"]

        if int(row["frames_with_face"]) == 0:
            print(f"  SKIP (no face): {clip_id}")
            skipped.append(clip_id)
            continue

        feats = build_feature_vector(feature_csv)
        if feats is None:
            print(f"  SKIP (empty CSV): {clip_id}")
            skipped.append(clip_id)
            continue

        label = 1 if label_str == "fake" else 0
        X.append(feats)
        y.append(label)
        clip_ids.append(clip_id)

        csv_out_row = {"clip_id": clip_id}
        for name, val in zip(FEATURE_NAMES, feats):
            csv_out_row[name] = round(val, 6)
        csv_out_row["label"] = label_str
        csv_out_rows.append(csv_out_row)

    if skipped:
        print(f"\nWARNING: Skipped {len(skipped)} clips with no detected face: {skipped}\n")

    print(f"Usable clips: {len(X)}  ({sum(y)} fake, {len(y)-sum(y)} real)\n")

    # Save per-clip feature CSV (needed by fusion module)
    os.makedirs(os.path.dirname(VIDEO_FEATURES_OUT), exist_ok=True)
    fieldnames = ["clip_id"] + FEATURE_NAMES + ["label"]
    with open(VIDEO_FEATURES_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_out_rows)
    print(f"Per-clip video features saved to: {VIDEO_FEATURES_OUT}\n")

    if len(X) < 10:
        print("ERROR: Too few usable clips. Check face extraction output.")
        return

    # -- 1. 80/20 stratified split ------------------------------------------
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)

    print("=== Train/Test Split (80/20) ===")
    print(f"Test set: {len(y_te)} clips")
    print(f"Accuracy: {accuracy_score(y_te, y_pred):.3f}\n")
    print("Classification report (0=real, 1=fake):")
    print(classification_report(y_te, y_pred, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_te, y_pred))
    print()

    # -- 2. 5-fold cross-validation ------------------------------------------
    print("=== 5-Fold Cross-Validation (full dataset) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf_cv = RandomForestClassifier(n_estimators=200, random_state=42)
    scores = cross_val_score(clf_cv, X, y, cv=cv, scoring="accuracy")
    print(f"Fold accuracies : {[round(s, 3) for s in scores]}")
    print(f"Mean CV accuracy: {scores.mean():.3f}  (+/- {scores.std():.3f})\n")

    # -- 3. Feature importances (full-data model) ----------------------------
    clf_full = RandomForestClassifier(n_estimators=200, random_state=42)
    clf_full.fit(X, y)
    print("=== Feature Importances ===")
    importances = sorted(
        zip(FEATURE_NAMES, clf_full.feature_importances_),
        key=lambda x: -x[1]
    )
    for name, imp in importances:
        print(f"  {name:<22s} {imp:.4f}")

    # -- 4. Save model -------------------------------------------------------
    os.makedirs("models", exist_ok=True)
    joblib.dump(clf_full, MODEL_OUT)
    print(f"\nModel saved to: {MODEL_OUT}")

    # -- Summary -------------------------------------------------------------
    print("\n" + "="*55)
    print("VIDEO MODULE SUMMARY (FakeAVCeleb subset)")
    print("="*55)
    print(f"  Dataset        : FakeAVCeleb (80 clips, 40/40)")
    print(f"  Feature vector : {len(FEATURE_NAMES)} MAR + jitter features")
    print(f"  Clips used     : {len(X)} / {len(manifest_rows)}")
    print(f"  80/20 accuracy : {accuracy_score(y_te, y_pred):.3f}")
    print(f"  5-fold CV mean : {scores.mean():.3f} (+/- {scores.std():.3f})")
    print(f"\n  Compare to FF++ video-only baseline: ~0.600 CV")
    print(f"  (FF++ uses different clips with no audio -- cross-dataset only)")


if __name__ == "__main__":
    main()
