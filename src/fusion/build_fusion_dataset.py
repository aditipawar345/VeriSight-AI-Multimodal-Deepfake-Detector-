"""
Phase 4, Step 1: Join audio + video + text feature CSVs on clip_id.

Reads:
  data/audio/audio_features.csv      -- 32 features
  data/features_av/video_features.csv -- 8 features
  data/text/text_features.csv        -- 8 features

All three share the same 80 clip_ids (from av_manifest.csv), so the
inner join should lose zero rows. If any clip is missing from a modality
table, it is dropped and reported -- keeps fusion dataset clean.

Writes: data/fusion/fusion_features.csv
  columns: clip_id, <32 audio feats>, <8 video feats>, <8 text feats>, label

Run from project root:
    python src/fusion/build_fusion_dataset.py
"""

import os
import csv

AUDIO_FEATURES  = os.path.join("data", "audio", "audio_features.csv")
VIDEO_FEATURES  = os.path.join("data", "features_av", "video_features.csv")
TEXT_FEATURES   = os.path.join("data", "text", "text_features.csv")
FUSION_OUT      = os.path.join("data", "fusion", "fusion_features.csv")


def load_csv_as_dict(path, id_col="clip_id"):
    """Load a CSV keyed by id_col. Returns {clip_id: row_dict}."""
    table = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            table[row[id_col]] = row
    return table


def feature_cols(table):
    """Return feature column names (everything except clip_id and label)."""
    sample = next(iter(table.values()))
    return [k for k in sample.keys() if k not in ("clip_id", "label")]


def main():
    for path in [AUDIO_FEATURES, VIDEO_FEATURES, TEXT_FEATURES]:
        if not os.path.exists(path):
            print(f"ERROR: {path} not found.")
            return

    audio_table = load_csv_as_dict(AUDIO_FEATURES)
    video_table = load_csv_as_dict(VIDEO_FEATURES)
    text_table  = load_csv_as_dict(TEXT_FEATURES)

    audio_cols = feature_cols(audio_table)
    video_cols = feature_cols(video_table)
    text_cols  = feature_cols(text_table)

    print(f"Audio features : {len(audio_cols)}  ({len(audio_table)} clips)")
    print(f"Video features : {len(video_cols)}  ({len(video_table)} clips)")
    print(f"Text features  : {len(text_cols)}  ({len(text_table)} clips)")

    # Inner join on clip_id
    all_ids = set(audio_table) & set(video_table) & set(text_table)
    dropped_audio = set(audio_table) - all_ids
    dropped_video = set(video_table) - all_ids
    dropped_text  = set(text_table)  - all_ids

    if dropped_audio or dropped_video or dropped_text:
        print(f"\nWARNING: clips dropped from join:")
        if dropped_audio: print(f"  missing in audio: {dropped_audio}")
        if dropped_video: print(f"  missing in video: {dropped_video}")
        if dropped_text:  print(f"  missing in text : {dropped_text}")

    # Build fused rows, sorted by clip_id for reproducibility
    fused_rows = []
    for clip_id in sorted(all_ids):
        a_row = audio_table[clip_id]
        v_row = video_table[clip_id]
        t_row = text_table[clip_id]

        label = a_row["label"]   # all three agree -- use audio as source of truth
        fused = {"clip_id": clip_id}
        for col in audio_cols:
            fused[f"aud_{col}"] = a_row[col]
        for col in video_cols:
            fused[f"vid_{col}"] = v_row[col]
        for col in text_cols:
            fused[f"txt_{col}"] = t_row[col]
        fused["label"] = label
        fused_rows.append(fused)

    os.makedirs(os.path.dirname(FUSION_OUT), exist_ok=True)
    prefixed_audio = [f"aud_{c}" for c in audio_cols]
    prefixed_video = [f"vid_{c}" for c in video_cols]
    prefixed_text  = [f"txt_{c}" for c in text_cols]
    fieldnames = ["clip_id"] + prefixed_audio + prefixed_video + prefixed_text + ["label"]

    with open(FUSION_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(fused_rows)

    real_n = sum(1 for r in fused_rows if r["label"] == "real")
    fake_n = len(fused_rows) - real_n
    total_feats = len(audio_cols) + len(video_cols) + len(text_cols)

    print(f"\nFusion dataset written to: {FUSION_OUT}")
    print(f"  Clips   : {len(fused_rows)}  ({real_n} real, {fake_n} fake)")
    print(f"  Features: {total_feats}  "
          f"({len(audio_cols)} audio + {len(video_cols)} video + {len(text_cols)} text)")
    print(f"  Columns : {len(fieldnames)} total (incl. clip_id + label)")


if __name__ == "__main__":
    main()
