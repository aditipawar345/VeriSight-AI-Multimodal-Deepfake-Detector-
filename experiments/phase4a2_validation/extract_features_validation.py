"""
Phase 4A.2: Large-Scale Independent Visual Validation
Step 2: Batch Feature Extraction for 300 Independent Test Clips
Uses frozen ExpandedVideoFeatureExtractor from Phase 3/4A.
"""

import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path("C:/deepfake-detector")
os.chdir(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import numpy as np
import cv2

from experiments.video_expansion.expanded_feature_extractor import extract_expanded_features

EXP_DIR = PROJECT_ROOT / "experiments" / "phase4a2_validation"
MANIFEST_PATH = EXP_DIR / "speaker_disjoint_manifest.csv"
OUTPUT_FEATURES_CSV = EXP_DIR / "independent_features_extracted.csv"
FAILURES_CSV = EXP_DIR / "tracking_failures.csv"

def compute_video_lighting(video_path, max_frames=50):
    """Compute average frame luminance (Y in YCrCb) to quantify lighting conditions."""
    cap = cv2.VideoCapture(str(video_path))
    luminance_vals = []
    count = 0
    while count < max_frames:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        luminance_vals.append(float(np.mean(ycrcb[:, :, 0])))
        count += 1
    cap.release()
    return float(np.mean(luminance_vals)) if luminance_vals else 128.0

def process_single_video(row_tuple):
    idx, row = row_tuple
    clip_id = row["clip_id"]
    video_path = row["absolute_path"]
    
    t0 = time.time()
    try:
        # Compute lighting for robustness analysis
        lighting_val = compute_video_lighting(video_path, max_frames=30)
        
        # Frozen feature extractor (max_frames=300, ~12 seconds)
        feats = extract_expanded_features(video_path, max_frames=300)
        total_time = round(time.time() - t0, 3)
        
        if feats is None:
            return {
                "success": False,
                "clip_id": clip_id,
                "video_path": video_path,
                "split_label": row["split_label"],
                "error": "Face detection / tracking failure (0 valid face frames)",
                "total_time": total_time
            }
        
        # Metadata
        feats["clip_id"] = clip_id
        feats["split_label"] = row["split_label"]
        feats["target_class"] = int(row["target_class"])
        feats["type"] = row["type"]
        feats["method"] = row["method"]
        feats["race"] = row["race"]
        feats["gender"] = row["gender"]
        feats["speaker_source_id"] = row["speaker_source_id"]
        feats["speaker_audio_target"] = row["speaker_audio_target"] if pd.notna(row["speaker_audio_target"]) else "-"
        feats["width"] = int(row["width"])
        feats["height"] = int(row["height"])
        feats["fps"] = float(row["fps"])
        feats["duration_s"] = float(row["duration_s"])
        feats["file_size_bytes"] = int(row["file_size_bytes"])
        feats["lighting_luminance"] = round(lighting_val, 2)
        feats["extraction_time_s"] = total_time
        feats["success"] = True
        return feats
        
    except Exception as e:
        return {
            "success": False,
            "clip_id": clip_id,
            "video_path": video_path,
            "split_label": row["split_label"],
            "error": str(e),
            "total_time": round(time.time() - t0, 3)
        }

def main():
    print("=" * 80)
    print("VeriSight AI – Phase 4A.2: Independent Batch Feature Extraction")
    print(f"Loading manifest: {MANIFEST_PATH}")
    print("=" * 80)
    
    manifest_df = pd.read_csv(MANIFEST_PATH)
    total_clips = len(manifest_df)
    print(f"Total Clips in Manifest: {total_clips} (150 Real, 150 Fake)")
    
    # Check for existing results to allow seamless resumption if interrupted
    done_ids = set()
    extracted_records = []
    failed_records = []
    
    if OUTPUT_FEATURES_CSV.exists():
        existing_df = pd.read_csv(OUTPUT_FEATURES_CSV)
        done_ids = set(existing_df["clip_id"])
        extracted_records = existing_df.to_dict(orient="records")
        print(f"Found {len(done_ids)} previously extracted clips. Resuming...")
        
    remaining_rows = [
        (idx, row) for idx, row in manifest_df.iterrows()
        if row["clip_id"] not in done_ids
    ]
    print(f"Clips remaining to process: {len(remaining_rows)}")
    
    if len(remaining_rows) > 0:
        n_workers = 6  # 6 workers on 8-core machine for smooth throughput
        start_time = time.time()
        completed_count = 0
        
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_clip = {
                executor.submit(process_single_video, r_tuple): r_tuple[1]["clip_id"]
                for r_tuple in remaining_rows
            }
            
            for future in as_completed(future_to_clip):
                clip_id = future_to_clip[future]
                completed_count += 1
                try:
                    result = future.result()
                    if result is not None and result.get("success", False):
                        del result["success"]
                        extracted_records.append(result)
                        print(f"[{completed_count}/{len(remaining_rows)}] OK: {clip_id} ({result.get('fps_processed', 0)} fps, {result.get('extraction_time_s', 0)}s)")
                    else:
                        print(f"[{completed_count}/{len(remaining_rows)}] FAIL: {clip_id} -> {result.get('error', 'unknown')}")
                        failed_records.append(result)
                except Exception as exc:
                    print(f"[{completed_count}/{len(remaining_rows)}] EXCEPTION: {clip_id} -> {exc}")
                    failed_records.append({"clip_id": clip_id, "error": str(exc), "success": False})
                
                # Checkpoint progress every 25 clips
                if completed_count % 25 == 0:
                    temp_df = pd.DataFrame(extracted_records)
                    temp_df.to_csv(OUTPUT_FEATURES_CSV, index=False)
                    print(f"--> Checkpoint saved: {len(temp_df)} records.")
        
        elapsed_total = time.time() - start_time
        print(f"\nBatch extraction complete in {elapsed_total:.1f}s ({elapsed_total/len(remaining_rows):.2f}s per clip).")
    
    # Save final results
    final_df = pd.DataFrame(extracted_records)
    final_df.to_csv(OUTPUT_FEATURES_CSV, index=False)
    print(f"Saved extracted features ({len(final_df)} rows) to: {OUTPUT_FEATURES_CSV}")
    
    # Save failures if any
    fail_df = pd.DataFrame(failed_records)
    fail_df.to_csv(FAILURES_CSV, index=False)
    print(f"Saved failures ({len(fail_df)} rows) to: {FAILURES_CSV}")

if __name__ == "__main__":
    main()
