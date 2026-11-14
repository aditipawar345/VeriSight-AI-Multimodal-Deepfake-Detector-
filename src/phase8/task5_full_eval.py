"""
Task 5 V2: Pre-Registered SyncNet Evaluation across all 170 Transcoded Clips.
Computes audio-visual synchronization confidence for:
  - Genuine Reals (FakeAVCeleb real & CelebV-HQ real, n=85)
  - RVfAu (RTVC voice cloning, n=20)
  - FVfAu (Wav2Lip & Faceswap + audio clone, n=20)
  - FVrAu (Wav2Lip, FSGAN, Faceswap with real audio, n=20)
  - Modern Fakes (TalkingHeadBench diffusion avatars, n=25)

Evaluates:
  1. RVfAu vs Real AUC (Expected > 0.50)
  2. FVrAu-Wav2Lip vs Real AUC (Expected <= 0.50)
  3. Modern Fakes vs Real AUC
  4. Two-sample stratified cluster bootstrap CIs (2,000 resamples)
"""

import os
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TRANSCODED_DIR, DATA_DIR
from src.phase8.task5_syncnet import SyncNetFeatureExtractor

def parse_cluster_id(clip_id: str) -> str:
    # Cluster grouping rule: link by idXXXXX or source video ID
    import re
    match = re.search(r"id\d{5}", clip_id)
    if match:
        return match.group(0)
    match_yt = re.search(r"[a-zA-Z0-9_-]{11}", clip_id)
    if match_yt:
        return match_yt.group(0)
    return clip_id

def cluster_bootstrap_auc(y_true, scores, clusters, n_resamples=2000, seed=42):
    rng = np.random.RandomState(seed)
    unique_clusters = np.unique(clusters)
    cluster_to_indices = {c: np.where(clusters == c)[0] for c in unique_clusters}
    
    boot_aucs = []
    for _ in range(n_resamples):
        sampled_c = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        idx = np.concatenate([cluster_to_indices[c] for c in sampled_c])
        y_b = y_true[idx]
        s_b = scores[idx]
        if len(np.unique(y_b)) < 2:
            continue
        boot_aucs.append(roc_auc_score(y_b, s_b))
        
    if len(boot_aucs) == 0:
        return np.nan, np.nan
    ci_low = np.percentile(boot_aucs, 2.5)
    ci_high = np.percentile(boot_aucs, 97.5)
    return ci_low, ci_high

def main():
    print("=" * 70)
    print("Task 5 V2: SyncNet Full Benchmark on 170 Transcoded Clips")
    print("=" * 70)

    manifest_path = TRANSCODED_DIR / "transcoded_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    print(f"Loaded manifest with {len(manifest)} clips.")

    weights_path = DATA_DIR / "syncnet_weights" / "syncnet_v2.model"
    extractor = SyncNetFeatureExtractor(weights_path=weights_path)
    print("SyncNet Extractor loaded.\n")

    out_csv = DATA_DIR.parent / "results" / "phase8" / "syncnet_transcoded_170clips.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Cache handling if interrupted
    if out_csv.exists():
        df_existing = pd.read_csv(out_csv)
        done_ids = set(df_existing["clip_id"])
        records = df_existing.to_dict("records")
        print(f"Resuming from existing cache: {len(done_ids)} clips already processed.")
    else:
        done_ids = set()
        records = []

    for i, row in manifest.iterrows():
        clip_id = row["clip_id"]
        if clip_id in done_ids:
            continue

        clip_path = row["transcoded_path"]
        if not os.path.exists(clip_path):
            continue

        t0 = time.time()
        res = extractor.extract_sync_features(clip_path)
        elapsed = time.time() - t0

        records.append({
            "clip_id": clip_id,
            "label": row["label"],
            "corpus": row["corpus"],
            "source_type": row["source"],
            "sync_confidence": res["sync_confidence"],
            "sync_offset_frames": res["sync_offset_frames"],
            "sync_reliable": res["sync_reliable"],
            "elapsed_sec": round(elapsed, 2)
        })

        if len(records) % 10 == 0:
            pd.DataFrame(records).to_csv(out_csv, index=False)
            print(f"[{len(records)}/{len(manifest)}] Processed {clip_id} -> Conf: {res['sync_confidence']:.4f}")

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)
    print(f"\nAll features extracted and saved to: {out_csv}\n")

    # Statistical Evaluation under Pre-Registered Convention:
    # Fake has LOWER sync confidence -> score = -sync_confidence
    df["cluster"] = df["clip_id"].apply(parse_cluster_id)
    reals = df[df["label"] == "real"]

    print("=" * 70)
    print("Pre-Registered Hypothesis Evaluation (Fake score = -sync_confidence)")
    print("=" * 70)

    # 1. RVfAu (Voice Cloning) vs Reals
    rvfau = df[df["clip_id"].str.contains("RVfAu")]
    sub1 = pd.concat([reals, rvfau])
    y_true1 = (sub1["label"] == "fake").astype(int).values
    scores1 = -sub1["sync_confidence"].values
    auc1 = roc_auc_score(y_true1, scores1)
    ci1_low, ci1_high = cluster_bootstrap_auc(y_true1, scores1, sub1["cluster"].values)
    print(f"1. RVfAu (Voice Clone) vs Real (n_fake={len(rvfau)}, n_real={len(reals)}):")
    print(f"   AUC: {auc1:.4f} [95% CI: {ci1_low:.4f}, {ci1_high:.4f}] (Expected > 0.50)")

    # 2. FVrAu-Wav2Lip vs Reals
    wav2lip = df[df["clip_id"].str.contains("FVrAu") & df["clip_id"].str.contains("wavtolip")]
    if len(wav2lip) > 0:
        sub2 = pd.concat([reals, wav2lip])
        y_true2 = (sub2["label"] == "fake").astype(int).values
        scores2 = -sub2["sync_confidence"].values
        auc2 = roc_auc_score(y_true2, scores2)
        ci2_low, ci2_high = cluster_bootstrap_auc(y_true2, scores2, sub2["cluster"].values)
        print(f"\n2. FVrAu-Wav2Lip vs Real (n_fake={len(wav2lip)}, n_real={len(reals)}):")
        print(f"   AUC: {auc2:.4f} [95% CI: {ci2_low:.4f}, {ci2_high:.4f}] (Expected <= 0.50)")

    # 3. Modern Fakes (TalkingHeadBench) vs Reals
    modern_fakes = df[df["clip_id"].str.contains("ModernFake")]
    if len(modern_fakes) > 0:
        sub3 = pd.concat([reals, modern_fakes])
        y_true3 = (sub3["label"] == "fake").astype(int).values
        scores3 = -sub3["sync_confidence"].values
        auc3 = roc_auc_score(y_true3, scores3)
        ci3_low, ci3_high = cluster_bootstrap_auc(y_true3, scores3, sub3["cluster"].values)
        print(f"\n3. Modern Fakes (TalkingHeadBench) vs Real (n_fake={len(modern_fakes)}, n_real={len(reals)}):")
        print(f"   AUC: {auc3:.4f} [95% CI: {ci3_low:.4f}, {ci3_high:.4f}]")

    print("=" * 70)

if __name__ == "__main__":
    main()
