"""
Source-video identity audit:
- Extract 11-character YouTube video tokens from filenames and paths (e.g. 1lsGWpwnl1M).
- Check if any source ID appears on both dev and test sides under the induced-subgraph split.
- Add source IDs as links in the identity graph.
- Report test counts after removing source-video overlapping clips.
"""

import re
import pandas as pd
from pathlib import Path

def extract_ids(text):
    if not isinstance(text, str):
        return set()
    return set(re.findall(r"id\d{5}", text))

def extract_source_video_ids(text):
    if not isinstance(text, str):
        return set()
    # 11-char YouTube ID pattern (alphanumeric, -, _)
    # Typically preceded by underscore and followed by underscore or dot
    tokens = re.findall(r"(?:^|[_/])([a-zA-Z0-9_-]{11})(?:[_.]|$)", text)
    # Filter out common non-ID 11-char patterns if any
    return set(tokens)

class DSU:
    def __init__(self):
        self.p = {}
    def find(self, x):
        if x not in self.p:
            self.p[x] = x
            return x
        if self.p[x] == x:
            return x
        self.p[x] = self.find(self.p[x])
        return self.p[x]
    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.p[rx] = ry

def main():
    meta_df = pd.read_csv("data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/meta_data.csv")

    row_spk = []
    row_src = []
    for idx, row in meta_df.iterrows():
        s = set()
        for col in ["source", "target1", "target2"]:
            val = str(row[col]) if pd.notna(row[col]) else ""
            s.update(extract_ids(val))
        s.update(extract_ids(str(row["path"])))
        row_spk.append(s)
        
        # Source video token
        vids = extract_source_video_ids(str(row["path"]))
        row_src.append(vids)

    meta_df["speakers"] = row_spk
    meta_df["source_videos"] = row_src

    # Under Definition A-reported (185 used speakers)
    df170 = pd.read_csv("data/transcoded/fusion_features_transcoded.csv")
    spk_170 = set().union(*[extract_ids(c) for c in df170["clip_id"]])
    df_ext = pd.read_csv("data/manifests/new_extracted_features.csv")
    spk_ext = set().union(*[extract_ids(c) for c in df_ext["clip_id"]])
    used_speakers = spk_170.union(spk_ext)

    all_spk = set().union(*row_spk)
    untouched_speakers = all_spk - used_speakers

    # Initial speaker-level induced split
    test_mask = meta_df["speakers"].apply(lambda s: len(s) > 0 and s.issubset(untouched_speakers))
    dev_mask = meta_df["speakers"].apply(lambda s: len(s) > 0 and s.issubset(used_speakers))

    df_test = meta_df[test_mask]
    df_dev = meta_df[dev_mask]

    # Check source video overlap
    test_src_vids = set().union(*df_test["source_videos"])
    dev_src_vids = set().union(*df_dev["source_videos"])
    overlapping_src_vids = test_src_vids.intersection(dev_src_vids)

    print("=" * 80)
    print("Source-Video Identity Audit (11-Character YouTube IDs)")
    print("=" * 80)
    print(f"Total unique source-video tokens in DEV:  {len(dev_src_vids)}")
    print(f"Total unique source-video tokens in TEST: {len(test_src_vids)}")
    print(f"Overlapping source-video tokens across DEV and TEST: {len(overlapping_src_vids)}")

    if len(overlapping_src_vids) > 0:
        print(f"Examples of overlapping source IDs: {list(overlapping_src_vids)[:5]}")
        # Drop test clips sharing any source video ID with DEV
        has_overlap = df_test["source_videos"].apply(lambda sv: len(sv.intersection(dev_src_vids)) > 0)
        df_test_cleaned = df_test[~has_overlap]
        n_real_clean = (df_test_cleaned["type"] == "RealVideo-RealAudio").sum()
        n_fake_clean = (df_test_cleaned["type"] != "RealVideo-RealAudio").sum()
        print(f"\nAfter dropping source-video overlapping clips from TEST:")
        print(f"  Test Real Clips: {n_real_clean}")
        print(f"  Test Fake Clips: {n_fake_clean}")
        print(f"  Total Cleaned Test Clips: {len(df_test_cleaned)}")
        print(f"  Survives >= 300 per class? {'YES' if n_real_clean >= 300 and n_fake_clean >= 300 else 'NO'}")
    else:
        print("Zero source-video overlap detected between DEV and TEST!")

    # Now add source IDs as links in the global DSU graph
    dsu_full = DSU()
    for s_set, v_set in zip(row_spk, row_src):
        all_nodes = list(s_set) + list(v_set)
        for i in range(len(all_nodes) - 1):
            dsu_full.union(all_nodes[i], all_nodes[i + 1])

    used_clusters = {dsu_full.find(s) for s in used_speakers}
    test_mask_full = meta_df.apply(lambda r: all(dsu_full.find(node) not in used_clusters for node in list(r["speakers"]) + list(r["source_videos"])), axis=1)
    df_test_full = meta_df[test_mask_full]
    n_real_full = (df_test_full["type"] == "RealVideo-RealAudio").sum()
    n_fake_full = (df_test_full["type"] != "RealVideo-RealAudio").sum()
    print(f"\nFull Graph DSU (linking Speaker IDs AND Source-Video IDs):")
    print(f"  Untouched Test Real Clips: {n_real_full}")
    print(f"  Untouched Test Fake Clips: {n_fake_full}")
    print(f"  Survives >= 300 per class? {'YES' if n_real_full >= 300 and n_fake_full >= 300 else 'NO'}")
    print("=" * 80)

if __name__ == "__main__":
    main()
