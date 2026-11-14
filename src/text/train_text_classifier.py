"""
Phase 3, Step 3: Train a Real/Fake text classifier on NLP transcript features.

Same structure as audio and video classifiers:
  - Stratified 80/20 split + 5-fold CV
  - Feature importances from full-data model
  - Saves model to models/text_classifier.joblib

Run from project root:
    python src/text/train_text_classifier.py
"""

import os
import csv
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

FEATURES_CSV = os.path.join("data", "text", "text_features.csv")
MODEL_OUT    = os.path.join("models", "text_classifier.joblib")


def load_dataset(csv_path):
    X, y, clip_ids = [], [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        feature_names = [c for c in reader.fieldnames
                         if c not in ("clip_id", "label")]
        for row in reader:
            X.append([float(row[fn]) for fn in feature_names])
            y.append(1 if row["label"] == "fake" else 0)
            clip_ids.append(row["clip_id"])
    return X, y, clip_ids, feature_names


def main():
    if not os.path.exists(FEATURES_CSV):
        print(f"ERROR: {FEATURES_CSV} not found. Run extract_text_features.py first.")
        return

    X, y, clip_ids, feature_names = load_dataset(FEATURES_CSV)
    print(f"Loaded {len(X)} clips  ({sum(y)} fake, {len(y)-sum(y)} real)")
    print(f"Feature vector size: {len(feature_names)}\n")

    if len(X) < 10:
        print("ERROR: Too few samples to train.")
        return

    # -- 1. 80/20 split -------------------------------------------------------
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

    # -- 2. 5-fold CV --------------------------------------------------------
    print("=== 5-Fold Cross-Validation ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf_cv = RandomForestClassifier(n_estimators=200, random_state=42)
    scores = cross_val_score(clf_cv, X, y, cv=cv, scoring="accuracy")
    print(f"Fold accuracies : {[round(s, 3) for s in scores]}")
    print(f"Mean CV accuracy: {scores.mean():.3f}  (+/- {scores.std():.3f})\n")

    # -- 3. Feature importances ----------------------------------------------
    clf_full = RandomForestClassifier(n_estimators=200, random_state=42)
    clf_full.fit(X, y)
    print("=== Feature Importances ===")
    importances = sorted(
        zip(feature_names, clf_full.feature_importances_),
        key=lambda x: -x[1]
    )
    for name, imp in importances:
        print(f"  {name:<22s} {imp:.4f}")

    # -- 4. Save model -------------------------------------------------------
    os.makedirs("models", exist_ok=True)
    joblib.dump(clf_full, MODEL_OUT)
    print(f"\nModel saved to: {MODEL_OUT}")

    print("\n" + "="*50)
    print("TEXT MODULE SUMMARY")
    print("="*50)
    print(f"  Dataset        : FakeAVCeleb (80 clips, 40/40)")
    print(f"  Feature vector : {len(feature_names)} NLP features")
    print(f"  80/20 accuracy : {accuracy_score(y_te, y_pred):.3f}")
    print(f"  5-fold CV mean : {scores.mean():.3f} (+/- {scores.std():.3f})")


if __name__ == "__main__":
    main()
