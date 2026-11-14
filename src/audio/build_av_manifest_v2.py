"""
Phase 2.5, Step 1: Build 120-clip manifest with fake_type column.

Extends av_manifest.csv (80 clips) by adding:
  - 20 new clips from FakeVideo-RealAudio  (video fake, audio real -> video_fake)
  - 20 new clips from RealVideo-RealAudio  (no overlap with original 40 -> real)

Final manifest: 60 real + 60 fake = 120 clips
  fake_type values:
    "real"       -- RealVideo-RealAudio
    "audio_fake" -- RealVideo-FakeAudio or FakeVideo-FakeAudio (audio manipulated)
    "video_fake" -- FakeVideo-RealAudio (video manipulated, audio genuine)

Writes:
  data/audio_visual/av_manifest_v2.csv  (all 120 clips)
  data/audio_visual/av_manifest_v2_new.csv  (40 new clips only, for incremental extraction)

Run from project root:
    python src/audio/build_av_manifest_v2.py
"""

import os, csv, random

DATASET_ROOT    = os.path.join("data","audio_visual","FakeAVCeleb_v1.2","FakeAVCeleb_v1.2")
MANIFEST_V1     = os.path.join("data","audio_visual","av_manifest.csv")
MANIFEST_V2     = os.path.join("data","audio_visual","av_manifest_v2.csv")
MANIFEST_NEW    = os.path.join("data","audio_visual","av_manifest_v2_new.csv")

RANDOM_SEED = 42

FAKE_TYPE_MAP = {
    "RealVideo-RealAudio":  "real",
    "RealVideo-FakeAudio":  "audio_fake",
    "FakeVideo-FakeAudio":  "audio_fake",
    "FakeVideo-RealAudio":  "video_fake",
}

def collect_mp4s(category_dir):
    mp4s = []
    for root, _dirs, files in os.walk(category_dir):
        for fname in files:
            if fname.lower().endswith(".mp4"):
                mp4s.append(os.path.abspath(os.path.join(root, fname)))
    return mp4s

def make_clip_id(video_path, category_name):
    category_dir = os.path.abspath(os.path.join(DATASET_ROOT, category_name))
    rel  = os.path.relpath(video_path, category_dir)
    slug = os.path.splitext(rel)[0]
    slug = slug.replace(os.sep,"_").replace("/","_").replace(" ","_")
    prefix_map = {
        "RealVideo-RealAudio": "RVrRA",
        "RealVideo-FakeAudio": "RVfAu",
        "FakeVideo-FakeAudio": "FVfAu",
        "FakeVideo-RealAudio": "FVrAu",
    }
    return f"{prefix_map.get(category_name, category_name[:5])}_{slug}"

def main():
    # -- Load original 80-clip manifest -----------------------------------
    with open(MANIFEST_V1, newline="", encoding="utf-8") as f:
        orig_rows = list(csv.DictReader(f))

    # Track already-used video paths to avoid overlap
    used_paths = {r["video_path"] for r in orig_rows}

    print(f"Original manifest: {len(orig_rows)} clips")

    # Add fake_type to original rows
    for r in orig_rows:
        r["fake_type"] = FAKE_TYPE_MAP.get(r["av_category"], "unknown")

    rng = random.Random(RANDOM_SEED)
    new_rows = []

    # -- Sample 20 new FakeVideo-RealAudio (video_fake) -------------------
    fvra_dir = os.path.join(DATASET_ROOT, "FakeVideo-RealAudio")
    all_fvra = [p for p in collect_mp4s(fvra_dir) if p not in used_paths]
    print(f"FakeVideo-RealAudio available (excl. used): {len(all_fvra)}")
    selected_fvra = rng.sample(all_fvra, 20)
    for vpath in selected_fvra:
        clip_id = make_clip_id(vpath, "FakeVideo-RealAudio")
        new_rows.append({
            "clip_id":     clip_id,
            "video_path":  vpath,
            "label":       "fake",
            "av_category": "FakeVideo-RealAudio",
            "fake_type":   "video_fake",
        })
        used_paths.add(vpath)
    print(f"  -> sampled 20 (video_fake)")

    # -- Sample 20 new RealVideo-RealAudio (real, no overlap) -------------
    rvra_dir = os.path.join(DATASET_ROOT, "RealVideo-RealAudio")
    all_rvra = [p for p in collect_mp4s(rvra_dir) if p not in used_paths]
    print(f"RealVideo-RealAudio available (excl. original 40): {len(all_rvra)}")
    selected_rvra = rng.sample(all_rvra, 20)
    for vpath in selected_rvra:
        clip_id = make_clip_id(vpath, "RealVideo-RealAudio")
        new_rows.append({
            "clip_id":     clip_id,
            "video_path":  vpath,
            "label":       "real",
            "av_category": "RealVideo-RealAudio",
            "fake_type":   "real",
        })
    print(f"  -> sampled 20 (real, no overlap with original 40)")

    rng.shuffle(new_rows)

    # -- Combine + write v2 manifest (120 clips) --------------------------
    all_rows = orig_rows + new_rows
    rng.shuffle(all_rows)

    fieldnames = ["clip_id","video_path","label","av_category","fake_type"]
    with open(MANIFEST_V2, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    with open(MANIFEST_NEW, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(new_rows)

    # -- Summary ----------------------------------------------------------
    total = len(all_rows)
    by_type = {}
    by_label = {}
    for r in all_rows:
        by_type[r["fake_type"]]  = by_type.get(r["fake_type"], 0)  + 1
        by_label[r["label"]]     = by_label.get(r["label"], 0)     + 1
    by_cat = {}
    for r in all_rows:
        by_cat[r["av_category"]] = by_cat.get(r["av_category"], 0) + 1

    print(f"\n{'='*55}")
    print(f"av_manifest_v2.csv written: {total} clips")
    print(f"{'='*55}")
    print(f"  By label  : {dict(sorted(by_label.items()))}")
    print(f"  By type   :")
    for t, n in sorted(by_type.items()):
        print(f"    {t:<15s}: {n}")
    print(f"  By category:")
    for c, n in sorted(by_cat.items()):
        print(f"    {c:<25s}: {n}")
    print(f"\n  New clips written to: {MANIFEST_NEW}  ({len(new_rows)} clips)")
    print(f"  Existing features will be REUSED for original 80 clips.")
    print(f"  Only the 40 new clips need extraction.")

if __name__ == "__main__":
    main()
