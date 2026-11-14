"""
Empirical Evaluation of Cross-Modal Consistency Features across 120 Clips.

Computes:
  1. av_correlation (raw zero-lag Pearson r between lip MAR and audio RMS energy)
  2. av_max_cross_corr (raw peak cross-correlation across +/- 0.5s window)
  3. optimal_lag_ms (raw latency offset in milliseconds at peak correlation)

Outputs:
  - data/fusion/consistency_features_120.csv
  - data/fusion/fusion_features_51.csv (48 baseline features + 3 consistency features)
  - Statistical distribution summary (Real vs Audio-Fake vs Video-Fake)
  - 5-fold CV comparison: 48 features vs 51 features (Random Forest, seed=42)
"""

import os, csv
import numpy as np
import librosa
from scipy.signal import correlate, correlation_lags
from scipy.stats import pearsonr, f_oneway
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import accuracy_score

MANIFEST_V2 = os.path.join("data", "audio_visual", "av_manifest_v2.csv")
FUSION_48   = os.path.join("data", "fusion", "fusion_features_v2.csv")
CONSISTENCY_OUT = os.path.join("data", "fusion", "consistency_features_120.csv")
FUSION_51_OUT   = os.path.join("data", "fusion", "fusion_features_51.csv")

RANDOM_SEED = 42

def compute_clip_consistency(csv_path, wav_path):
    timestamps, mars = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            timestamps.append(float(row["timestamp_ms"]) / 1000.0)
            mars.append(float(row["mar"]))

    if len(mars) < 10:
        return 0.0, 0.0, 0.0

    mar_arr = np.array(mars)
    target_times = np.array(timestamps)

    # Audio RMS energy envelope
    y, sr = librosa.load(wav_path, sr=16000, mono=True)
    if len(y) == 0:
        return 0.0, 0.0, 0.0

    hop_length = int(sr * 0.02)
    frame_length = int(sr * 0.05)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    if len(rms) > 1 and len(target_times) > 0:
        interp_rms = np.interp(target_times, rms_times, rms, left=0.0, right=0.0)
    else:
        interp_rms = np.zeros_like(target_times)

    m_std = np.std(mar_arr)
    r_std = np.std(interp_rms)
    if m_std < 1e-6 or r_std < 1e-6:
        return 0.0, 0.0, 0.0

    m_norm = (mar_arr - np.mean(mar_arr)) / m_std
    r_norm = (interp_rms - np.mean(interp_rms)) / r_std

    # Raw zero-lag Pearson correlation
    r_zero, _ = pearsonr(m_norm, r_norm)
    if np.isnan(r_zero):
        r_zero = 0.0

    # Cross-correlation across +/- 0.5s window
    dt = float(np.median(np.diff(target_times))) if len(target_times) > 1 else 0.04
    fps = 1.0 / dt if dt > 0 else 25.0
    window = int(round(fps * 0.5))

    xcorr = correlate(m_norm, r_norm, mode="full") / len(m_norm)
    lags = correlation_lags(len(m_norm), len(r_norm), mode="full")

    valid_idx = np.where(np.abs(lags) <= window)[0]
    if len(valid_idx) > 0:
        best_idx = valid_idx[np.argmax(xcorr[valid_idx])]
        max_r = float(xcorr[best_idx])
        opt_lag_frames = int(lags[best_idx])
        opt_lag_ms = float(opt_lag_frames * dt * 1000.0)
    else:
        max_r = r_zero
        opt_lag_ms = 0.0

    return round(float(r_zero), 4), round(float(max_r), 4), round(float(opt_lag_ms), 1)


def main():
    print("=" * 75)
    print("EXTRACTING RAW CROSS-MODAL CONSISTENCY FEATURES ACROSS ALL 120 CLIPS")
    print("=" * 75)

    with open(MANIFEST_V2, newline="", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))

    print(f"Total manifest clips: {len(manifest_rows)}\n")

    consistency_data = {}
    csv_rows = []

    for idx, row in enumerate(manifest_rows, 1):
        clip_id   = row["clip_id"]
        label     = row["label"]
        fake_type = row["fake_type"]

        csv_path = os.path.join("data", "features_av", label, f"{clip_id}.csv")
        wav_path = os.path.join("data", "audio", label, f"{clip_id}.wav")

        if not os.path.exists(csv_path) or not os.path.exists(wav_path):
            print(f"[{idx:03d}] Missing files for {clip_id}")
            continue

        r_zero, max_r, lag_ms = compute_clip_consistency(csv_path, wav_path)

        consistency_data[clip_id] = {
            "av_correlation": r_zero,
            "av_max_cross_corr": max_r,
            "optimal_lag_ms": lag_ms,
            "label": label,
            "fake_type": fake_type,
        }

        csv_rows.append({
            "clip_id": clip_id,
            "label": label,
            "fake_type": fake_type,
            "av_correlation": r_zero,
            "av_max_cross_corr": max_r,
            "optimal_lag_ms": lag_ms,
        })

        if idx % 20 == 0 or idx == len(manifest_rows):
            print(f"  Processed {idx:03d}/{len(manifest_rows)} clips...")

    # Save consistency_features_120.csv
    fieldnames_cons = ["clip_id", "label", "fake_type", "av_correlation", "av_max_cross_corr", "optimal_lag_ms"]
    with open(CONSISTENCY_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_cons)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nSaved consistency features: {CONSISTENCY_OUT}")

    # Build 51-feature dataset (inner join on clip_id)
    with open(FUSION_48, newline="", encoding="utf-8") as f:
        f48_reader = csv.DictReader(f)
        f48_rows = list(f48_reader)
        f48_fields = [c for c in f48_reader.fieldnames if c not in ("clip_id", "label", "fake_type")]

    f51_rows = []
    for r in f48_rows:
        cid = r["clip_id"]
        if cid in consistency_data:
            new_row = dict(r)
            new_row["av_correlation"]   = consistency_data[cid]["av_correlation"]
            new_row["av_max_cross_corr"] = consistency_data[cid]["av_max_cross_corr"]
            new_row["optimal_lag_ms"]    = consistency_data[cid]["optimal_lag_ms"]
            f51_rows.append(new_row)

    fieldnames_51 = ["clip_id"] + f48_fields + ["av_correlation", "av_max_cross_corr", "optimal_lag_ms"] + ["label", "fake_type"]
    with open(FUSION_51_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_51)
        writer.writeheader()
        writer.writerows(f51_rows)
    print(f"Saved 51-feature dataset: {FUSION_51_OUT} ({len(f51_rows)} rows)")

    # =========================================================================
    # PART 1: STATISTICAL DISTRIBUTION COMPARISON
    # =========================================================================
    print("\n" + "=" * 75)
    print("PART 1: DISTRIBUTION OF CONSISTENCY FEATURES BY FAKE_TYPE")
    print("=" * 75)

    types = ["real", "audio_fake", "video_fake"]
    feature_keys = ["av_correlation", "av_max_cross_corr", "optimal_lag_ms"]

    for feat in feature_keys:
        print(f"\n--- Feature: {feat} ---")
        print(f"  {'fake_type':<12s} {'Count':>6s} {'Mean':>9s} {'Std':>9s} {'Median':>9s} {'Min':>9s} {'Max':>9s} {'IQR(25-75%)':>16s}")
        print("  " + "-" * 72)

        grouped_vals = {}
        for t in types:
            vals = [consistency_data[cid][feat] for cid in consistency_data if consistency_data[cid]["fake_type"] == t]
            grouped_vals[t] = vals
            arr = np.array(vals)
            q25, q75 = np.percentile(arr, [25, 75])
            print(f"  {t:<12s} {len(vals):>6d} {arr.mean():>9.4f} {arr.std():>9.4f} {np.median(arr):>9.4f} {arr.min():>9.4f} {arr.max():>9.4f}  [{q25:.3f}, {q75:.3f}]")

        # One-way ANOVA to test statistical difference
        f_stat, p_val = f_oneway(grouped_vals["real"], grouped_vals["audio_fake"], grouped_vals["video_fake"])
        diff_str = "YES (Statistically Significant, p < 0.05)" if p_val < 0.05 else "NO (No Significant Difference, p >= 0.05)"
        print(f"  -> One-way ANOVA F-statistic = {f_stat:.3f}, p-value = {p_val:.4e} | Differ: {diff_str}")

    # =========================================================================
    # PART 2: MACHINE LEARNING BENCHMARK: 48 FEATURES vs 51 FEATURES
    # =========================================================================
    print("\n" + "=" * 75)
    print("PART 2: RETRAINING 5-FOLD CV RANDOM FOREST (48 vs 51 FEATURES)")
    print("=" * 75)

    # Prepare datasets
    X_48, y, fake_types = [], [], []
    X_51 = []

    for r in f51_rows:
        y.append(1 if r["label"] == "fake" else 0)
        fake_types.append(r["fake_type"])
        feats_48 = [float(r[col]) for col in f48_fields]
        feats_51 = feats_48 + [float(r["av_correlation"]), float(r["av_max_cross_corr"]), float(r["optimal_lag_ms"])]
        X_48.append(feats_48)
        X_51.append(feats_51)

    X_48 = np.array(X_48)
    X_51 = np.array(X_51)
    y    = np.array(y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    # 1. Baseline: 48 features
    rf_48 = RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED)
    scores_48 = cross_val_score(rf_48, X_48, y, cv=cv, scoring="accuracy")
    preds_48  = cross_val_predict(rf_48, X_48, y, cv=cv)

    # 2. Augmented: 51 features
    rf_51 = RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED)
    scores_51 = cross_val_score(rf_51, X_51, y, cv=cv, scoring="accuracy")
    preds_51  = cross_val_predict(rf_51, X_51, y, cv=cv)

    print("\n--- 5-Fold Cross-Validation Accuracy Comparison ---")
    print(f"  Fold               Baseline 48-Features      Augmented 51-Features        Difference")
    print("  " + "-" * 75)
    for i in range(5):
        diff = scores_51[i] - scores_48[i]
        diff_sign = "+" if diff >= 0 else ""
        print(f"  Fold {i+1}               {scores_48[i]*100:>6.2f}%                 {scores_51[i]*100:>6.2f}%              {diff_sign}{diff*100:>+5.2f} pp")

    print("  " + "-" * 75)
    mean_48 = float(np.mean(scores_48))
    std_48  = float(np.std(scores_48))
    mean_51 = float(np.mean(scores_51))
    std_51  = float(np.std(scores_51))
    overall_diff = mean_51 - mean_48
    diff_sign = "+" if overall_diff >= 0 else ""

    print(f"  MEAN CV ACCURACY:    {mean_48*100:>6.2f}% (±{std_48*100:.2f}%)       {mean_51*100:>6.2f}% (±{std_51*100:.2f}%)    {diff_sign}{overall_diff*100:>+5.2f} pp")

    if overall_diff > 0.005:
        verdict = "IMPROVED (+)"
    elif overall_diff < -0.005:
        verdict = "WORSE (-)"
    else:
        verdict = "STAYED FLAT (~)"

    print(f"\n  EMPIRICAL VERDICT: 5-Fold CV accuracy {verdict} ({mean_48*100:.2f}% -> {mean_51*100:.2f}%)")

    # =========================================================================
    # PER-MANIPULATION-TYPE HELD-OUT ACCURACY (48 vs 51)
    # =========================================================================
    print("\n--- Per-Manipulation-Type Breakdown (Held-Out Predictions) ---")
    print(f"  {'fake_type':<14s} {'Count':>6s}   {'Baseline (48)':>14s}   {'Augmented (51)':>15s}   {'Difference':>12s}")
    print("  " + "-" * 68)

    for t in types:
        mask = [ft == t for ft in fake_types]
        n_t = sum(mask)
        acc_48 = accuracy_score(y[mask], preds_48[mask])
        acc_51 = accuracy_score(y[mask], preds_51[mask])
        diff_t = (acc_51 - acc_48) * 100
        sign_t = "+" if diff_t >= 0 else ""
        print(f"  {t:<14s} {n_t:>6d}   {acc_48*100:>13.1f}%   {acc_51*100:>14.1f}%   {sign_t}{diff_t:>+10.1f} pp")

    # Feature Importance of the 3 new features in the 51-feature Random Forest
    rf_51_full = RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED)
    rf_51_full.fit(X_51, y)
    feature_names_51 = f48_fields + ["av_correlation", "av_max_cross_corr", "optimal_lag_ms"]
    importances = list(zip(feature_names_51, rf_51_full.feature_importances_))
    importances.sort(key=lambda x: -x[1])

    print("\n--- Feature Importance of Consistency Features in Full 51-Feature Model ---")
    for rank, (name, imp) in enumerate(importances, 1):
        if name in ("av_correlation", "av_max_cross_corr", "optimal_lag_ms"):
            print(f"  Rank #{rank:02d}/51: {name:<22s} Importance = {imp:.4f} ({imp*100:.2f}%)")


if __name__ == "__main__":
    main()
