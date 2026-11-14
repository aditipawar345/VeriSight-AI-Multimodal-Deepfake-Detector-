"""
Compute untouched speakers and induced-subgraph survival under four definitions:
Definition C: Any clip listed in any manifest (including the 480 candidate draw).
Definition B: Any clip read or processed by any script (170 transcoded + 30 control A + 20 hash check + 48 extracted).
Definition A-strict: Entered any model's training, validation, test or tuning data, or any reported metric (170-clip set only).
Definition A-reported: Previous report, counting 170-clip set + 48 extracted candidates.

For each:
- Untouched count
- Test real and fake counts after induced-subgraph split
- Whether >= 300 per class survives
"""

import re
import pandas as pd
from pathlib import Path

def extract_ids(text):
    if not isinstance(text, str):
        return set()
    return set(re.findall(r"id\d{5}", text))

def main():
    meta_df = pd.read_csv("data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/meta_data.csv")

    row_spk = []
    all_spk = set()
    for idx, row in meta_df.iterrows():
        s = set()
        for col in ["source", "target1", "target2"]:
            val = str(row[col]) if pd.notna(row[col]) else ""
            s.update(extract_ids(val))
        s.update(extract_ids(str(row["path"])))
        row_spk.append(s)
        all_spk.update(s)
    meta_df["speakers"] = row_spk

    # 1. 170-clip set
    df170 = pd.read_csv("data/transcoded/fusion_features_transcoded.csv")
    spk_170 = set().union(*[extract_ids(c) for c in df170["clip_id"]])

    # 2. 48 extracted candidates
    df_ext = pd.read_csv("data/manifests/new_extracted_features.csv")
    spk_ext = set().union(*[extract_ids(c) for c in df_ext["clip_id"]])

    # 3. 20 hash-check files (from 480 candidate draw)
    # The 20 hash check files were the first 20 transcoded files in data/transcoded/task3_new/
    task3_files = list(Path("data/transcoded/task3_new").glob("*.mp4"))
    spk_hash20 = set().union(*[extract_ids(p.name) for p in task3_files[:20]])

    # 4. Full 480 candidate draw
    df480 = pd.read_csv("data/manifests/new_sampled_clips.csv")
    spk_480 = set().union(*[extract_ids(val) for val in df480["source_path"]])

    defs = {
        "Definition C (Any manifest, incl. full 480 draw)": spk_170.union(spk_480),
        "Definition B (Read/processed: 170 + 48 ext + 20 hash)": spk_170.union(spk_ext).union(spk_hash20),
        "Definition A-reported (170 set + 48 extracted)": spk_170.union(spk_ext),
        "Definition A-strict (170 set only, model/metric data)": spk_170,
    }

    print("=" * 85)
    print("Untouched Speakers and Induced-Subgraph Survival Under 4 Definitions")
    print("=" * 85)

    records = []
    for d_name, used_set in defs.items():
        untouched = all_spk - used_set
        
        test_mask = meta_df["speakers"].apply(lambda s: len(s) > 0 and s.issubset(untouched))
        dev_mask = meta_df["speakers"].apply(lambda s: len(s) > 0 and s.issubset(used_set))
        
        df_test = meta_df[test_mask]
        df_dev = meta_df[dev_mask]
        
        n_real_test = (df_test["type"] == "RealVideo-RealAudio").sum()
        n_fake_test = (df_test["type"] != "RealVideo-RealAudio").sum()
        survives = (n_real_test >= 300) and (n_fake_test >= 300)
        
        records.append({
            "Definition": d_name,
            "Used Speakers": len(used_set),
            "Untouched Speakers": len(untouched),
            "Test Real Clips": n_real_test,
            "Test Fake Clips": n_fake_test,
            "Survives >= 300/class?": "YES" if survives else "NO"
        })

    res_df = pd.DataFrame(records)
    print(res_df.to_string(index=False))
    print("=" * 85)

if __name__ == "__main__":
    main()
