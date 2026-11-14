"""
Phase 1, Step 1: Build the master 80-clip manifest from FakeAVCeleb_v1.2.

Selects a balanced, reproducible subset:
  - 40 REAL clips from RealVideo-RealAudio
  - 20 FAKE clips from RealVideo-FakeAudio
  - 20 FAKE clips from FakeVideo-FakeAudio

All subsequent phases (video re-extraction, audio extraction, text
transcription, fusion) read this same manifest so every clip contributes
to every modality -- no alignment work needed before fusion.

Output: data/audio_visual/av_manifest.csv
Columns: clip_id, video_path, label, av_category

Run from project root:
    python src/audio/build_av_manifest.py
"""

import os
import csv
import random

# -- Paths ------------------------------------------------------------------
DATASET_ROOT = os.path.join(
    "data", "audio_visual", "FakeAVCeleb_v1.2", "FakeAVCeleb_v1.2"
)
OUTPUT_CSV = os.path.join("data", "audio_visual", "av_manifest.csv")

CATEGORIES = {
    "RealVideo-RealAudio": ("real", 40),
    "RealVideo-FakeAudio": ("fake", 20),
    "FakeVideo-FakeAudio": ("fake", 20),
}

RANDOM_SEED = 42


def collect_mp4s(category_dir):
    mp4s = []
    for root, _dirs, files in os.walk(category_dir):
        for fname in files:
            if fname.lower().endswith(".mp4"):
                mp4s.append(os.path.join(root, fname))
    return mp4s


def make_clip_id(video_path, category_name):
    category_dir = os.path.join(DATASET_ROOT, category_name)
    rel = os.path.relpath(video_path, category_dir)
    slug = os.path.splitext(rel)[0]
    slug = slug.replace(os.sep, "_").replace("/", "_").replace(" ", "_")
    prefix_map = {
        "RealVideo-RealAudio": "RVrRA",
        "RealVideo-FakeAudio": "RVfAu",
        "FakeVideo-FakeAudio": "FVfAu",
    }
    prefix = prefix_map.get(category_name, category_name[:5])
    return f"{prefix}_{slug}"


def main():
    if not os.path.isdir(DATASET_ROOT):
        print(f"ERROR: Dataset root not found: {DATASET_ROOT}")
        return

    rng = random.Random(RANDOM_SEED)
    rows = []

    for category_name, (label, n_samples) in CATEGORIES.items():
        category_dir = os.path.join(DATASET_ROOT, category_name)
        if not os.path.isdir(category_dir):
            print(f"WARNING: Category folder not found: {category_dir}")
            continue

        all_mp4s = collect_mp4s(category_dir)
        print(f"  {category_name}: found {len(all_mp4s)} .mp4 files")

        if len(all_mp4s) < n_samples:
            print(f"  WARNING: Only {len(all_mp4s)} found, wanted {n_samples}. Using all.")
            n_samples = len(all_mp4s)

        selected = rng.sample(all_mp4s, n_samples)

        for vpath in selected:
            clip_id = make_clip_id(vpath, category_name)
            rows.append({
                "clip_id":     clip_id,
                "video_path":  os.path.abspath(vpath),
                "label":       label,
                "av_category": category_name,
            })
        print(f"  -> sampled {n_samples} ({label})")

    rng.shuffle(rows)

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    fieldnames = ["clip_id", "video_path", "label", "av_category"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    real_count = sum(1 for r in rows if r["label"] == "real")
    fake_count = total - real_count
    print(f"\nManifest written to: {OUTPUT_CSV}")
    print(f"  Total clips : {total}")
    print(f"  Real  (0)   : {real_count}")
    print(f"  Fake  (1)   : {fake_count}")
    per_cat = {}
    for r in rows:
        per_cat[r["av_category"]] = per_cat.get(r["av_category"], 0) + 1
    for cat, cnt in sorted(per_cat.items()):
        print(f"    {cat}: {cnt}")


if __name__ == "__main__":
    main()
