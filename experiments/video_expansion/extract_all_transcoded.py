"""
Batch Extraction of Expanded Video Features across 170 Transcoded Clips.
Uses multi-processing for fast, deterministic extraction.
Saves to experiments/video_expansion/expanded_features_transcoded.csv.
"""

import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
from tqdm import tqdm

from experiments.video_expansion.expanded_feature_extractor import extract_expanded_features
EXP_DIR = PROJECT_ROOT / "experiments" / "video_expansion"
OUTPUT_CSV = EXP_DIR / "expanded_features_transcoded.csv"
MANIFEST_PATH = PROJECT_ROOT / "data" / "transcoded" / "transcoded_manifest.csv"

def process_single_video(row_tuple):
    idx, row = row_tuple
    clip_id = row["clip_id"]
    video_path = row["transcoded_path"]
    label = row["label"]
    source = row["source"]
    corpus = row["corpus"]

    try:
        feats = extract_expanded_features(video_path, max_frames=300)
        if feats is None:
            return None
        feats["clip_id"] = clip_id
        feats["label"] = label
        feats["source"] = source
        feats["corpus"] = corpus
        feats["video_path"] = video_path
        return feats
    except Exception as e:
        print(f"[ERROR] Failed {clip_id}: {e}", file=sys.stderr)
        return None

def main():
    print("=" * 70)
    print("Batch Extracting 33 Expanded Video Features (170 Transcoded Clips)")
    print("=" * 70)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    m_df = pd.read_csv(MANIFEST_PATH)
    total_clips = len(m_df)
    print(f"Loaded {total_clips} clips from manifest.")

    # Check if already partially extracted
    existing_records = []
    done_ids = set()
    if OUTPUT_CSV.exists():
        try:
            prev_df = pd.read_csv(OUTPUT_CSV)
            if len(prev_df) > 0 and "clip_id" in prev_df.columns:
                done_ids = set(prev_df["clip_id"].dropna().tolist())
                existing_records = prev_df.to_dict(orient="records")
                print(f"Resuming: {len(done_ids)} clips already extracted.")
        except Exception:
            pass

    rows_to_process = [(idx, row) for idx, row in m_df.iterrows() if row["clip_id"] not in done_ids]
    print(f"Clips remaining to extract: {len(rows_to_process)}")

    if not rows_to_process:
        print("All clips already extracted!")
        return

    results = existing_records[:]
    t0 = time.time()
    
    # Run with 4 concurrent worker processes
    max_workers = 4
    print(f"Extracting with {max_workers} worker processes...")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_video, item): item[1]["clip_id"] for item in rows_to_process}
        
        count = 0
        for future in as_completed(futures):
            clip_id = futures[future]
            try:
                res = future.result()
                if res is not None:
                    results.append(res)
            except Exception as e:
                print(f"Exception on {clip_id}: {e}")

            count += 1
            if count % 10 == 0 or count == len(rows_to_process):
                elapsed = time.time() - t0
                rate = count / max(0.1, elapsed)
                rem = (len(rows_to_process) - count) / max(0.01, rate)
                print(f"Progress: [{len(results)}/{total_clips}] clips done ({count}/{len(rows_to_process)} processed) - {rate:.2f} clips/s, ~{rem:.0f}s left", flush=True)
                
                # Checkpoint to CSV
                temp_df = pd.DataFrame(results)
                temp_df.to_csv(OUTPUT_CSV, index=False)

    final_df = pd.DataFrame(results)
    final_df.to_csv(OUTPUT_CSV, index=False)
    total_elapsed = time.time() - t0
    print(f"\nCompleted extraction of {len(final_df)} clips in {total_elapsed:.1f}s.")
    print(f"Saved to: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
