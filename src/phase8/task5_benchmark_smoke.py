"""
Task 5 V2: 10-Clip SyncNet Benchmark and Smoke Test.
Runs frozen SyncNet feature extraction on 10 held-out clips spanning:
  - Genuine Reals (FakeAVCeleb real & CelebV-HQ real)
  - Audio Fakes (RVfAu - RTVC voice clone)
  - Video Fakes (FVrAu - Wav2Lip, FSGAN)
  - Modern Fakes (TalkingHeadBench)

Validates execution without manual patching and logs sync confidence separation.
"""

import os
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TRANSCODED_DIR, DATA_DIR
from src.phase8.task5_syncnet import SyncNetFeatureExtractor

def main():
    print("=" * 65)
    print("Task 5 V2: SyncNet Smoke Test & Preliminary Evaluation (10 Clips)")
    print("=" * 65)

    weights_path = DATA_DIR / "syncnet_weights" / "syncnet_v2.model"
    if not weights_path.exists():
        print(f"[ERROR] SyncNet weights file not found at: {weights_path}")
        print("Please run: venv\\Scripts\\python.exe src\\phase8\\download_syncnet_weights.py")
        sys.exit(1)

    print(f"Loading frozen SyncNet from: {weights_path}")
    extractor = SyncNetFeatureExtractor(weights_path=weights_path)
    print("Extractor initialized successfully.\n")

    # Locate 10 representative clips across categories from data/transcoded/ subdirectories
    transcoded_files = list(TRANSCODED_DIR.rglob("*.mp4"))
    if not transcoded_files:
        print(f"[ERROR] No transcoded .mp4 files found in {TRANSCODED_DIR}")
        sys.exit(1)

    # Pick samples from different groups if recognizable by name
    reals = [p for p in transcoded_files if "RealVideo-RealAudio" in p.name or "celebvhq" in p.name]
    rvfau = [p for p in transcoded_files if "RealVideo-FakeAudio" in p.name]
    fvrau = [p for p in transcoded_files if "FakeVideo-RealAudio" in p.name]
    modern = [p for p in transcoded_files if "ModernFake" in p.name or "thb" in p.name]

    test_clips = []
    test_clips.extend(reals[:3])
    test_clips.extend(rvfau[:3])
    test_clips.extend(fvrau[:2])
    test_clips.extend(modern[:2])

    # If naming filter didn't get 10, fill from remainder
    for p in transcoded_files:
        if len(test_clips) >= 10:
            break
        if p not in test_clips:
            test_clips.append(p)

    print(f"Selected {len(test_clips)} test clips for smoke benchmark:")
    results = []

    for i, clip_path in enumerate(test_clips, 1):
        print(f"\n[{i}/{len(test_clips)}] Processing: {clip_path.name}")
        t0 = time.time()
        res = extractor.extract_sync_features(str(clip_path))
        elapsed = time.time() - t0
        
        conf = res["sync_confidence"]
        offset = res["sync_offset_frames"]
        reliable = res["sync_reliable"]

        # Tag category based on filename
        if "RealVideo-RealAudio" in clip_path.name or "celebvhq" in clip_path.name:
            cat = "Real"
        elif "RealVideo-FakeAudio" in clip_path.name:
            cat = "RVfAu (Audio Clone)"
        elif "FakeVideo-RealAudio" in clip_path.name:
            cat = "FVrAu (Video Manipulation)"
        elif "ModernFake" in clip_path.name or "thb" in clip_path.name:
            cat = "Modern Fake"
        else:
            cat = "Unknown"

        print(f"    Category: {cat}")
        print(f"    Sync Confidence: {conf:.4f} | Frame Offset: {offset:2d} | Reliable: {reliable} | Time: {elapsed:.2f}s")

        results.append({
            "clip_name": clip_path.name,
            "category": cat,
            "sync_confidence": conf,
            "sync_offset_frames": offset,
            "reliable": reliable,
            "elapsed_sec": round(elapsed, 2)
        })

    df = pd.DataFrame(results)
    out_dir = DATA_DIR.parent / "results" / "phase8"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "syncnet_smoke_10clips.csv"
    df.to_csv(out_csv, index=False)

    print("\n" + "=" * 65)
    print("Smoke Benchmark Completed Successfully!")
    print(f"Results saved to: {out_csv}")
    print("\nSummary by Category:")
    summary = df.groupby("category")["sync_confidence"].agg(["count", "mean", "std", "min", "max"])
    print(summary.to_string())
    print("=" * 65)

if __name__ == "__main__":
    main()
