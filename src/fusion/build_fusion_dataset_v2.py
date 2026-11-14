"""
Phase 2.5, Step 4: Rebuild fusion CSV from the 120-clip feature files.

Same logic as build_fusion_dataset.py but reads from files that now
contain 120 rows (80 original + 40 new). Also joins in fake_type from
av_manifest_v2.csv for use by evaluate_by_fake_type.py.

Writes: data/fusion/fusion_features_v2.csv
  columns: clip_id, <32 aud_*>, <8 vid_*>, <8 txt_*>, label, fake_type

Run from project root:
    python src/fusion/build_fusion_dataset_v2.py
"""

import os, csv

AUDIO_FEATURES   = os.path.join("data","audio","audio_features.csv")
VIDEO_FEATURES   = os.path.join("data","features_av","video_features.csv")
TEXT_FEATURES    = os.path.join("data","text","text_features.csv")
MANIFEST_V2      = os.path.join("data","audio_visual","av_manifest_v2.csv")
FUSION_OUT       = os.path.join("data","fusion","fusion_features_v2.csv")

def load_as_dict(path, id_col="clip_id"):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {r[id_col]: r for r in reader}

def feature_cols(table):
    sample = next(iter(table.values()))
    return [k for k in sample.keys() if k not in ("clip_id","label")]

def main():
    for p in [AUDIO_FEATURES, VIDEO_FEATURES, TEXT_FEATURES, MANIFEST_V2]:
        if not os.path.exists(p):
            print(f"ERROR: {p} not found.")
            return

    audio_t = load_as_dict(AUDIO_FEATURES)
    video_t = load_as_dict(VIDEO_FEATURES)
    text_t  = load_as_dict(TEXT_FEATURES)
    # fake_type lookup from v2 manifest
    with open(MANIFEST_V2, newline="", encoding="utf-8") as f:
        fake_type_map = {r["clip_id"]: r["fake_type"] for r in csv.DictReader(f)}

    audio_cols = feature_cols(audio_t)
    video_cols = feature_cols(video_t)
    text_cols  = feature_cols(text_t)

    print(f"Audio : {len(audio_cols)} features, {len(audio_t)} clips")
    print(f"Video : {len(video_cols)} features, {len(video_t)} clips")
    print(f"Text  : {len(text_cols)} features, {len(text_t)} clips")

    all_ids = set(audio_t) & set(video_t) & set(text_t)
    dropped = (set(audio_t)|set(video_t)|set(text_t)) - all_ids
    if dropped:
        print(f"WARNING: {len(dropped)} clip(s) missing from at least one modality: {dropped}")

    fused_rows = []
    for clip_id in sorted(all_ids):
        a, v, t = audio_t[clip_id], video_t[clip_id], text_t[clip_id]
        label     = a["label"]
        fake_type = fake_type_map.get(clip_id, "unknown")
        row = {"clip_id": clip_id}
        for c in audio_cols: row[f"aud_{c}"] = a[c]
        for c in video_cols: row[f"vid_{c}"] = v[c]
        for c in text_cols:  row[f"txt_{c}"] = t[c]
        row["label"]     = label
        row["fake_type"] = fake_type
        fused_rows.append(row)

    pa = [f"aud_{c}" for c in audio_cols]
    pv = [f"vid_{c}" for c in video_cols]
    pt = [f"txt_{c}" for c in text_cols]
    fieldnames = ["clip_id"] + pa + pv + pt + ["label","fake_type"]

    os.makedirs(os.path.dirname(FUSION_OUT), exist_ok=True)
    with open(FUSION_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(fused_rows)

    by_type = {}
    for r in fused_rows:
        by_type[r["fake_type"]] = by_type.get(r["fake_type"],0)+1
    real_n = sum(1 for r in fused_rows if r["label"]=="real")

    print(f"\nFusion v2 written to: {FUSION_OUT}")
    print(f"  Total clips : {len(fused_rows)}  ({real_n} real, {len(fused_rows)-real_n} fake)")
    print(f"  Features    : {len(pa)+len(pv)+len(pt)} ({len(pa)} audio + {len(pv)} video + {len(pt)} text)")
    print(f"  By fake_type:")
    for t_name, cnt in sorted(by_type.items()):
        print(f"    {t_name:<15s}: {cnt}")

if __name__ == "__main__":
    main()
