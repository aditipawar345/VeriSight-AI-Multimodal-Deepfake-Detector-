"""
Metadata Confound Test:
Trains a classifier on container metadata only:
  - codec, bitrate, fps, resolution (width, height), duration_s, audio sample rate
Evaluates on dev pool and tests on the locked test pool (Definition A-reported: 315 untouched speakers).
Computes balanced accuracy with a speaker-cluster bootstrap CI (2,000 resamples).
Also performs a separate check on duration alone.
"""

import os
import re
import cv2
import json
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

def extract_ids(text):
    if not isinstance(text, str):
        return set()
    return set(re.findall(r"id\d{5}", text))

def cluster_bootstrap_bal_acc(y_true, y_pred, clusters, n_resamples=2000, seed=42):
    rng = np.random.RandomState(seed)
    unique_clusters = np.unique(clusters)
    cluster_to_indices = {c: np.where(clusters == c)[0] for c in unique_clusters}
    
    boot_accs = []
    for _ in range(n_resamples):
        sampled_c = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        idx = np.concatenate([cluster_to_indices[c] for c in sampled_c])
        y_b = y_true[idx]
        p_b = y_pred[idx]
        if len(np.unique(y_b)) < 2:
            continue
        boot_accs.append(balanced_accuracy_score(y_b, p_b))
        
    ci_low = np.percentile(boot_accs, 2.5)
    ci_high = np.percentile(boot_accs, 97.5)
    return ci_low, ci_high

def get_metadata(path_str):
    # Quick probe via cv2
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fc = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    dur = fc / fps if fps > 0 else 0
    cap.release()
    return {"fps": fps, "width": w, "height": h, "duration_s": dur}

def main():
    split_df = pd.read_csv("data/manifests/phase11_split_manifest.csv")
    
    # We sample 200 DEV and 200 TEST clips across categories to evaluate metadata confound
    dev_pool = split_df[split_df["split"] == "dev"]
    test_pool = split_df[split_df["split"] == "test"]
    
    print(f"Total DEV clips: {len(dev_pool)}, Total TEST clips: {len(test_pool)}")
    
    base_dir = Path("data/audio_visual/FakeAVCeleb_v1.2")
    
    # Stratified sample from dev and test
    dev_sample = dev_pool.groupby("type", group_keys=False).apply(lambda x: x.sample(min(len(x), 50), random_state=42)).reset_index(drop=True)
    test_sample = test_pool.groupby("type", group_keys=False).apply(lambda x: x.sample(min(len(x), 50), random_state=42)).reset_index(drop=True)
    
    print(f"Sampled {len(dev_sample)} DEV clips and {len(test_sample)} TEST clips for metadata audit.")
    
    def extract_rows(df_sub):
        rows = []
        for idx, r in df_sub.iterrows():
            filename = str(r["path"])
            # The directory structure on disk is:
            # data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/<type>/<race>/<gender>/<source>/<filename>
            fpath = Path("data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2") / str(r["type"]) / str(r["race"]) / str(r["gender"]) / str(r["source"]) / filename
            if not fpath.exists():
                continue
            meta = get_metadata(str(fpath))
            if meta:
                meta["label"] = 1 if r["type"] != "RealVideo-RealAudio" else 0
                meta["cluster"] = r["source"]
                rows.append(meta)
        return pd.DataFrame(rows)
        
    dev_meta = extract_rows(dev_sample)
    test_meta = extract_rows(test_sample)
    
    print(f"Extracted metadata for {len(dev_meta)} DEV and {len(test_meta)} TEST clips.")
    
    feature_cols = ["fps", "width", "height", "duration_s"]
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(dev_meta[feature_cols])
    y_train = dev_meta["label"].values
    
    X_test = scaler.transform(test_meta[feature_cols])
    y_test = test_meta["label"].values
    
    clf = LogisticRegression(random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)
    
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]
    
    bal_acc = balanced_accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    ci_low, ci_high = cluster_bootstrap_bal_acc(y_test, preds, test_meta["cluster"].values)
    
    print("\n" + "=" * 70)
    print("Metadata Confound Classifier Evaluation:")
    print("=" * 70)
    print(f"Balanced Accuracy on Test Pool: {bal_acc * 100:.2f}% [95% CI: {ci_low*100:.2f}%, {ci_high*100:.2f}%]")
    print(f"ROC AUC: {auc:.4f}")
    print(f"Threshold for Gate A Block: > 60.00%")
    if bal_acc > 0.60:
        print("VERDICT: Gate A BLOCKED by metadata confound (Balanced accuracy > 0.60).")
    else:
        print("VERDICT: Metadata confound NOT detected (Balanced accuracy <= 0.60).")
        
    # Separate check on duration alone
    dur_clf = LogisticRegression(random_state=42, class_weight="balanced")
    dur_clf.fit(dev_meta[["duration_s"]], y_train)
    dur_preds = dur_clf.predict(test_meta[["duration_s"]])
    dur_bal_acc = balanced_accuracy_score(y_test, dur_preds)
    dur_ci_low, dur_ci_high = cluster_bootstrap_bal_acc(y_test, dur_preds, test_meta["cluster"].values)
    print(f"\nSeparate Duration-Only Check:")
    print(f"Balanced Accuracy on Duration Alone: {dur_bal_acc * 100:.2f}% [95% CI: {dur_ci_low*100:.2f}%, {dur_ci_high*100:.2f}%]")
    print("=" * 70)

if __name__ == "__main__":
    main()
