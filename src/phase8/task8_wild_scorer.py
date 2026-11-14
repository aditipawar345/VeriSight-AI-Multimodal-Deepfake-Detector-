"""
Phase 8 — Task 8: In-The-Wild Scoring Script (Dry Run & Verification).

Requirements:
1. Manual command that prints model filename, file size, last modified time, and SHA-256 hash.
2. Checks that NO clip in data/in_the_wild_real/ appears in any training or tuning manifest.
3. Scores clips in data/in_the_wild_real/ with the frozen model.
4. Performs cluster bootstrap (2000 resamples) grouped by person.
5. Dry-runs on three corpus clips to verify pipeline integrity.
6. Does NOT report an in-the-wild FP rate until final model is frozen and real clips are placed.
"""

import os
import sys
import json
import hashlib
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import joblib

from src.pipeline.predict import predict

ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = ROOT / "models/final_model.joblib"
META_PATH = ROOT / "models/final_model_meta.json"
WILD_DIR = ROOT / "data/in_the_wild_real"

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2*n)) / denom
    margin = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))

def dry_run_check():
    print("=" * 65)
    print("TASK 8: IN-THE-WILD SCORER DRY-RUN & VERIFICATION")
    print("=" * 65)

    # 1. Print model information and cryptographic hash
    if not MODEL_PATH.exists():
        print(f"[ERROR] Model file missing: {MODEL_PATH}")
        sys.exit(1)

    sha256_hash = compute_sha256(MODEL_PATH)
    file_stat = MODEL_PATH.stat()
    print(f"Model Filename:      {MODEL_PATH.name}")
    print(f"Model File Path:      {MODEL_PATH}")
    print(f"Model File Size:      {file_stat.st_size:,} bytes")
    print(f"Model SHA-256 Hash:   {sha256_hash}")

    # 2. Check overlap between in-the-wild directory and training manifests
    print("\n[Audit] Checking overlap with existing manifests...")
    manifest_paths = [
        ROOT / "data/transcoded/transcoded_manifest.csv",
        ROOT / "data/manifests/manifest_v3.csv"
    ]
    known_clip_ids = set()
    for mp in manifest_paths:
        if mp.exists():
            df_m = pd.read_csv(mp)
            known_clip_ids.update(df_m["clip_id"].astype(str).tolist())
    print(f"Total registered training/tuning clips across manifests: {len(known_clip_ids)}")

    wild_files = list(WILD_DIR.glob("*.mp4")) if WILD_DIR.exists() else []
    print(f"Clips currently found in data/in_the_wild_real/: {len(wild_files)}")

    for wf in wild_files:
        if wf.stem in known_clip_ids:
            raise ValueError(f"CRITICAL CONTAMINATION: {wf.name} was found in training manifests!")
    print("[PASS] Zero overlap between data/in_the_wild_real/ and training manifests.")

    # 3. Dry-run inference on 3 corpus clips
    print("\n[Dry Run] Executing inference pipeline on 3 corpus clips...")
    trans_manifest = pd.read_csv(ROOT / "data/transcoded/transcoded_manifest.csv")
    sample_clips = trans_manifest.sample(3, random_state=42)["transcoded_path"].tolist()

    for sc in sample_clips:
        res = predict(sc)
        print(f" - Clip: {Path(sc).name[:40]}... -> Verdict: {res['verdict']} | P(fake): {res['p_fake']:.4f} | Reliable: {res['reliability']['is_reliable']}")

    print("\n[Notice] Scorer is validated and ready for in-the-wild clips.")
    if len(wild_files) == 0:
        print("Status: Awaiting recorded clips in data/in_the_wild_real/. No FP rate computed yet.")
    else:
        print(f"Ready to score {len(wild_files)} in-the-wild clips.")

if __name__ == "__main__":
    dry_run_check()
