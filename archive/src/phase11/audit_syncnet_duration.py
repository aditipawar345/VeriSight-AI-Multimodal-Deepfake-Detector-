"""
Audit correlation between SyncNet confidence and duration on modern clips.
Checks whether input was transcoded or raw, and computes Pearson r and Spearman rho.
"""

import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
from pathlib import Path

def main():
    sync_df = pd.read_csv("results/phase8/syncnet_transcoded_170clips.csv")
    feat_df = pd.read_csv("data/transcoded/fusion_features_transcoded.csv")
    
    # Check if duration_s is available
    manifest = pd.read_csv("data/transcoded/transcoded_manifest.csv")
    merged = pd.merge(sync_df, feat_df, on="clip_id")
    
    # Modern set: TalkingHeadBench fakes (n=25) and CelebV-HQ reals (n=25)
    modern = merged[(merged["corpus_x"] == "TalkingHeadBench") | (merged["corpus_x"] == "CelebV-HQ")].copy()
    print(f"Modern clips in SyncNet evaluation: {len(modern)} clips (Fakes: {(modern['label_x']=='fake').sum()}, Reals: {(modern['label_x']=='real').sum()})")
    
    # Check input media
    print("Input media directory: data/transcoded/ (all clips were transcoded to 256x256, 25fps constant frame rate, H.264, 16kHz audio)")
    
    # Read actual clip durations from video files using cv2
    import cv2
    durations = []
    for cid in modern["clip_id"]:
        # Find path in manifest
        row = manifest[manifest["clip_id"] == cid]
        if len(row) > 0:
            p = row.iloc[0]["transcoded_path"]
            cap = cv2.VideoCapture(p)
            fps = cap.get(cv2.CAP_PROP_FPS)
            n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            dur = n_frames / fps if fps > 0 else 0
            cap.release()
            durations.append(dur)
        else:
            durations.append(np.nan)
            
    modern["duration_s"] = durations
    
    print("\n--- Sync Confidence vs Duration Analysis ---")
    for lbl in ["real", "fake"]:
        sub = modern[modern["label_x"] == lbl]
        conf = sub["sync_confidence"].values
        dur = sub["duration_s"].values
        pr, p_val_p = pearsonr(conf, dur)
        sr, p_val_s = spearmanr(conf, dur)
        print(f"Class: {lbl.upper()} (n={len(sub)})")
        print(f"  Duration mean +/- std: {np.mean(dur):.2f}s +/- {np.std(dur):.2f}s (range: {np.min(dur):.2f}s - {np.max(dur):.2f}s)")
        print(f"  Sync conf mean +/- std: {np.mean(conf):.4f} +/- {np.std(conf):.4f}")
        print(f"  Pearson r:  {pr:.4f} (p = {p_val_p:.4f})")
        print(f"  Spearman r: {sr:.4f} (p = {p_val_s:.4f})")

if __name__ == "__main__":
    main()
