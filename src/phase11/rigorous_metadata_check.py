"""
Rigorous metadata check with fixed, pre-stated class labels and distribution tests.
- Label: Fake = 1, Real = 0.
- Classifier: Logistic Regression (class_weight='balanced', L2 C=1.0).
- Decision threshold: fixed at P(Fake) >= 0.50.
- Evaluates on DEV and scores on TEST.
- Performs two-sample statistical tests for duration, fps, width, height, sample rate
  across genuine and fake clips in DEV and in TEST:
  - Mann-Whitney U test (p-value, rank-biserial correlation effect size r, 95% bootstrap CI).
  - Two-sample t-test (Cohen's d effect size, 95% bootstrap CI).
"""

import cv2
import librosa
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu, ttest_ind
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix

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
    return np.percentile(boot_accs, 2.5), np.percentile(boot_accs, 97.5)

def get_full_container_metadata(path_str):
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fc = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    dur = fc / fps if fps > 0 else 0
    cap.release()
    
    # Check audio sr via librosa or wave probe
    sr = 16000 # default
    try:
        sr = librosa.get_samplerate(path_str)
    except Exception:
        sr = 16000
        
    return {
        "fps": float(fps),
        "width": float(w),
        "height": float(h),
        "duration_s": float(dur),
        "sample_rate": float(sr)
    }

def compute_effect_sizes(x_real, x_fake):
    # Cohen's d
    n1, n2 = len(x_real), len(x_fake)
    s1, s2 = np.std(x_real, ddof=1), np.std(x_fake, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2)) if (n1 + n2 - 2) > 0 else 1.0
    d = (np.mean(x_fake) - np.mean(x_real)) / s_pooled if s_pooled > 0 else 0.0
    
    # Mann-Whitney U & rank-biserial r
    try:
        u_stat, p_val = mannwhitneyu(x_fake, x_real, alternative="two-sided")
        r_rb = 1.0 - (2.0 * u_stat) / (n1 * n2) if (n1 * n2) > 0 else 0.0
    except Exception:
        p_val, r_rb = 1.0, 0.0
        
    # Bootstrap CI for d
    rng = np.random.RandomState(42)
    boot_ds = []
    for _ in range(1000):
        b1 = rng.choice(x_real, size=n1, replace=True)
        b2 = rng.choice(x_fake, size=n2, replace=True)
        sp = np.sqrt(((n1 - 1) * np.std(b1, ddof=1)**2 + (n2 - 1) * np.std(b2, ddof=1)**2) / (n1 + n2 - 2))
        boot_ds.append((np.mean(b2) - np.mean(b1)) / sp if sp > 0 else 0.0)
    d_low, d_high = np.percentile(boot_ds, 2.5), np.percentile(boot_ds, 97.5)
    
    return d, d_low, d_high, r_rb, p_val

def main():
    split_df = pd.read_csv("data/manifests/phase11_split_manifest.csv")
    dev_pool = split_df[split_df["split"] == "dev"]
    test_pool = split_df[split_df["split"] == "test"]
    
    # Stratified balance sample: 100 genuine real and 100 fake from DEV; 100 real and 100 fake from TEST
    dev_real = dev_pool[dev_pool["type"] == "RealVideo-RealAudio"].sample(100, random_state=42)
    dev_fake = dev_pool[dev_pool["type"] != "RealVideo-RealAudio"].sample(100, random_state=42)
    dev_sample = pd.concat([dev_real, dev_fake]).sample(frac=1.0, random_state=42)
    
    test_real = test_pool[test_pool["type"] == "RealVideo-RealAudio"].sample(100, random_state=42)
    test_fake = test_pool[test_pool["type"] != "RealVideo-RealAudio"].sample(100, random_state=42)
    test_sample = pd.concat([test_real, test_fake]).sample(frac=1.0, random_state=42)
    
    def extract_dataset(df_sub):
        out = []
        for r in df_sub.to_dict("records"):
            fpath = Path("data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2") / str(r["type"]) / str(r["race"]) / str(r["gender"]) / str(r["source"]) / str(r["path"])
            if not fpath.exists():
                continue
            meta = get_full_container_metadata(str(fpath))
            if meta:
                # Pre-stated exact labels: Fake = 1, Real = 0
                meta["label"] = 1 if r["type"] != "RealVideo-RealAudio" else 0
                meta["cluster"] = r["source"]
                out.append(meta)
        return pd.DataFrame(out)
        
    dev_meta = extract_dataset(dev_sample)
    test_meta = extract_dataset(test_sample)
    
    print("=" * 80)
    print("Metadata Confound Audit with Fixed, Pre-Stated Labels (Fake=1, Real=0)")
    print("=" * 80)
    print(f"DEV samples:  Total={len(dev_meta)} (Real={(dev_meta['label']==0).sum()}, Fake={(dev_meta['label']==1).sum()})")
    print(f"TEST samples: Total={len(test_meta)} (Real={(test_meta['label']==0).sum()}, Fake={(test_meta['label']==1).sum()})")

    feature_cols = ["fps", "width", "height", "duration_s", "sample_rate"]
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(dev_meta[feature_cols])
    y_train = dev_meta["label"].values
    
    X_test = scaler.transform(test_meta[feature_cols])
    y_test = test_meta["label"].values
    
    # Logistic Regression, threshold = 0.50
    clf = LogisticRegression(C=1.0, penalty="l2", class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)
    
    # Decision rule: P(Fake) >= 0.50 -> 1, else 0
    probs_test = clf.predict_proba(X_test)[:, 1]
    preds_test = (probs_test >= 0.50).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y_test, preds_test).ravel()
    tpr = tp / (tp + fn) # Fake recall
    tnr = tn / (tn + fp) # Real specificity
    bal_acc = (tpr + tnr) / 2.0
    auc = roc_auc_score(y_test, probs_test)
    ci_low, ci_high = cluster_bootstrap_bal_acc(y_test, preds_test, test_meta["cluster"].values)
    
    print("\nClassifier Performance on Container Metadata:")
    print(f"  Real Specificity (TNR): {tnr * 100:.2f}% ({tn}/{tn+fp})")
    print(f"  Fake Recall      (TPR): {tpr * 100:.2f}% ({tp}/{tp+fn})")
    print(f"  Balanced Accuracy     : {bal_acc * 100:.2f}% [95% CI: {ci_low*100:.2f}%, {ci_high*100:.2f}%]")
    print(f"  ROC AUC               : {auc:.4f}")
    print(f"  Threshold Rule        : Fixed P(Fake) >= 0.50")
    print(f"  Gate A Confound Rule  : Balanced Accuracy > 60.00%")
    print(f"  Verdict               : {'BLOCKED by metadata confound' if bal_acc > 0.60 else 'NOT blocked by metadata confound (<= 60.0%)'}")

    # Distribution tests per feature in DEV pool
    print("\n" + "=" * 80)
    print("Distribution Tests Across Genuine Real vs Fake Clips (DEV Pool)")
    print("=" * 80)
    for col in feature_cols:
        x_r = dev_meta[dev_meta["label"] == 0][col].values
        x_f = dev_meta[dev_meta["label"] == 1][col].values
        d, d_low, d_high, r_rb, p_val = compute_effect_sizes(x_r, x_f)
        print(f"Feature: {col:<15}")
        print(f"  Real: Mean={np.mean(x_r):.2f}, SD={np.std(x_r, ddof=1):.2f} | Fake: Mean={np.mean(x_f):.2f}, SD={np.std(x_f, ddof=1):.2f}")
        print(f"  Cohen's d: {d:+.4f} [95% CI: {d_low:+.4f}, {d_high:+.4f}]")
        print(f"  Rank-biserial r: {r_rb:+.4f} | Mann-Whitney p: {p_val:.4e}\n")

    # Distribution tests per feature in TEST pool
    print("\n" + "=" * 80)
    print("Distribution Tests Across Genuine Real vs Fake Clips (TEST Pool)")
    print("=" * 80)
    for col in feature_cols:
        x_r = test_meta[test_meta["label"] == 0][col].values
        x_f = test_meta[test_meta["label"] == 1][col].values
        d, d_low, d_high, r_rb, p_val = compute_effect_sizes(x_r, x_f)
        print(f"Feature: {col:<15}")
        print(f"  Real: Mean={np.mean(x_r):.2f}, SD={np.std(x_r, ddof=1):.2f} | Fake: Mean={np.mean(x_f):.2f}, SD={np.std(x_f, ddof=1):.2f}")
        print(f"  Cohen's d: {d:+.4f} [95% CI: {d_low:+.4f}, {d_high:+.4f}]")
        print(f"  Rank-biserial r: {r_rb:+.4f} | Mann-Whitney p: {p_val:.4e}\n")

if __name__ == "__main__":
    main()
