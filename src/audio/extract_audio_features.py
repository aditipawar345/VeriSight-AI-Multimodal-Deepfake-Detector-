"""
Phase 1, Step 3: Extract audio features from each .wav in audio_manifest.csv.

Features per clip (32 total):
  - 13 MFCCs x (mean + std) = 26
  - Spectral centroid mean + std = 2
  - Zero-crossing rate mean + std = 2
  - RMS energy mean + std = 2

Writes: data/audio/audio_features.csv
Columns: clip_id, f0..f31 (named), label

Run from project root:
    python src/audio/extract_audio_features.py
"""

import os
import csv
import numpy as np
import librosa

MANIFEST_IN  = os.path.join("data", "audio", "audio_manifest.csv")
FEATURES_OUT = os.path.join("data", "audio", "audio_features.csv")

N_MFCC = 13
SR     = 22050   # resample target (librosa default)


def extract_features(wav_path):
    """Return a list of 32 floats, or None on failure."""
    try:
        y, sr = librosa.load(wav_path, sr=SR, mono=True)
    except Exception as e:
        print(f"     -> librosa load error: {e}")
        return None

    if len(y) == 0:
        return None

    # MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)  # (13, T)
    mfcc_means = mfcc.mean(axis=1).tolist()
    mfcc_stds  = mfcc.std(axis=1).tolist()

    # Spectral centroid
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    cent_mean = float(cent.mean())
    cent_std  = float(cent.std())

    # Zero-crossing rate
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    zcr_mean = float(zcr.mean())
    zcr_std  = float(zcr.std())

    # RMS energy
    rms = librosa.feature.rms(y=y)[0]
    rms_mean = float(rms.mean())
    rms_std  = float(rms.std())

    return (
        mfcc_means + mfcc_stds
        + [cent_mean, cent_std]
        + [zcr_mean, zcr_std]
        + [rms_mean, rms_std]
    )


def feature_names():
    names = []
    for i in range(N_MFCC):
        names.append(f"mfcc{i}_mean")
    for i in range(N_MFCC):
        names.append(f"mfcc{i}_std")
    names += ["centroid_mean", "centroid_std",
              "zcr_mean",      "zcr_std",
              "rms_mean",      "rms_std"]
    return names   # 32 names


def main():
    if not os.path.exists(MANIFEST_IN):
        print(f"ERROR: {MANIFEST_IN} not found. Run extract_audio_av.py first.")
        return

    with open(MANIFEST_IN, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Extracting audio features from {len(rows)} clips...\n")

    fnames = feature_names()
    out_rows = []
    failed   = []

    for i, row in enumerate(rows, 1):
        clip_id  = row["clip_id"]
        wav_path = row["audio_path"]
        label    = row["label"]
        print(f"[{i:02d}/{len(rows)}] {label:4s} | {clip_id[:55]}")

        feats = extract_features(wav_path)
        if feats is None:
            print("     -> skipped (extraction failed)")
            failed.append(clip_id)
            continue

        out_row = {"clip_id": clip_id}
        for name, val in zip(fnames, feats):
            out_row[name] = round(val, 6)
        out_row["label"] = label
        out_rows.append(out_row)

    fieldnames = ["clip_id"] + fnames + ["label"]
    with open(FEATURES_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    real_n = sum(1 for r in out_rows if r["label"] == "real")
    fake_n = len(out_rows) - real_n
    print(f"\nDone. Features extracted for {len(out_rows)} clips "
          f"({real_n} real, {fake_n} fake).")
    if failed:
        print(f"Failed ({len(failed)}): {failed}")
    print(f"Audio features saved to: {FEATURES_OUT}")
    print(f"Feature vector size: {len(fnames)}")


if __name__ == "__main__":
    main()
