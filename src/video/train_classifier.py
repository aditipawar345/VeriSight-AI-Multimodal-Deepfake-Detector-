"""
Step 7: Train a real/fake classifier on video-level lip-movement features.

Each video currently has one CSV row per frame. For classification we
need ONE feature vector per VIDEO, so this script summarizes each
video's frame-level MAR (Mouth Aspect Ratio) sequence and lip-landmark
movement into a fixed set of statistics:

  - mar_mean, mar_std, mar_min, mar_max, mar_range, mar_median
  - mar_frame_diff_mean: average frame-to-frame change in MAR
    (captures jitter / how erratically the mouth opens and closes)
  - lip_jitter_mean: average frame-to-frame movement of all lip
    landmark points combined (captures overall mouth-region motion
    smoothness)

With only 50 videos, a single train/test split gives a very small,
noisy test set - so this script does BOTH:
  1. A stratified 80/20 train/test split for a concrete confusion
     matrix and classification report
  2. 5-fold cross-validation across the full dataset for a more
     statistically reliable accuracy estimate

Run from the project root:
    python src/video/train_classifier.py
"""

import csv
import os
import statistics
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

MANIFEST_PATH = "data/features/manifest.csv"
MODEL_OUTPUT_PATH = "models/video_classifier.joblib"

NUM_LIP_POINTS = 39  # matches LIP_LANDMARK_INDICES length in extraction scripts


def load_video_rows(csv_path):
    """Loads mar values and lip landmark (x, y) pairs per frame from a feature CSV."""
    mars = []
    lip_points_per_frame = []  # list of [(x0,y0), (x1,y1), ...] per frame

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mars.append(float(row["mar"]))
            points = []
            for i in range(NUM_LIP_POINTS):
                x = float(row[f"lip_x_{i}"])
                y = float(row[f"lip_y_{i}"])
                points.append((x, y))
            lip_points_per_frame.append(points)

    return mars, lip_points_per_frame


def compute_lip_jitter(lip_points_per_frame):
    """Average frame-to-frame Euclidean movement, summed across all lip points."""
    if len(lip_points_per_frame) < 2:
        return 0.0
    total_movement = 0.0
    count = 0
    for prev_frame, curr_frame in zip(lip_points_per_frame, lip_points_per_frame[1:]):
        frame_movement = sum(
            ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
            for (px, py), (cx, cy) in zip(prev_frame, curr_frame)
        )
        total_movement += frame_movement
        count += 1
    return total_movement / count


def build_feature_vector(csv_path):
    mars, lip_points_per_frame = load_video_rows(csv_path)

    if len(mars) == 0:
        return None  # no face was ever detected in this video - skip it

    mar_mean = statistics.mean(mars)
    mar_std = statistics.pstdev(mars)
    mar_min = min(mars)
    mar_max = max(mars)
    mar_range = mar_max - mar_min
    mar_median = statistics.median(mars)

    frame_diffs = [abs(b - a) for a, b in zip(mars, mars[1:])]
    mar_frame_diff_mean = statistics.mean(frame_diffs) if frame_diffs else 0.0

    lip_jitter_mean = compute_lip_jitter(lip_points_per_frame)

    return [
        mar_mean, mar_std, mar_min, mar_max,
        mar_range, mar_median, mar_frame_diff_mean, lip_jitter_mean,
    ]


FEATURE_NAMES = [
    "mar_mean", "mar_std", "mar_min", "mar_max",
    "mar_range", "mar_median", "mar_frame_diff_mean", "lip_jitter_mean",
]


def main():
    if not os.path.exists(MANIFEST_PATH):
        print(f"ERROR: Manifest not found at {MANIFEST_PATH}. Run batch_extract_features.py first.")
        return

    X, y, video_names = [], [], []

    skipped = []
    with open(MANIFEST_PATH, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            features = build_feature_vector(row["feature_csv"])
            if features is None:
                skipped.append(os.path.basename(row["video_path"]))
                continue
            X.append(features)
            y.append(1 if row["label"] == "fake" else 0)  # 1 = fake, 0 = real
            video_names.append(os.path.basename(row["video_path"]))

    if skipped:
        print(f"WARNING: Skipped {len(skipped)} video(s) with no detected frames: {skipped}\n")

    print(f"Loaded {len(X)} videos ({sum(y)} fake, {len(y) - sum(y)} real)\n")

    # --- 1. Train/test split evaluation ---
    X_train, X_test, y_train, y_test, names_train, names_test = train_test_split(
        X, y, video_names, test_size=0.2, stratify=y, random_state=42
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    print("=== Train/Test Split Evaluation (80/20) ===")
    print(f"Test set size: {len(y_test)} videos")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}\n")
    print("Classification report (0=real, 1=fake):")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print()

    # --- 2. 5-fold cross-validation across full dataset ---
    print("=== 5-Fold Cross-Validation (full dataset) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf_cv = RandomForestClassifier(n_estimators=200, random_state=42)
    scores = cross_val_score(clf_cv, X, y, cv=cv, scoring="accuracy")
    print(f"Fold accuracies: {[round(s, 3) for s in scores]}")
    print(f"Mean accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})\n")

    # --- 3. Feature importances (from the full-data model) ---
    clf_full = RandomForestClassifier(n_estimators=200, random_state=42)
    clf_full.fit(X, y)
    print("=== Feature Importances ===")
    importances = sorted(zip(FEATURE_NAMES, clf_full.feature_importances_), key=lambda x: -x[1])
    for name, importance in importances:
        print(f"  {name:22s} {importance:.3f}")

    # --- 4. Save the final model (trained on all data) ---
    os.makedirs("models", exist_ok=True)
    joblib.dump(clf_full, MODEL_OUTPUT_PATH)
    print(f"\nModel saved to: {MODEL_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
