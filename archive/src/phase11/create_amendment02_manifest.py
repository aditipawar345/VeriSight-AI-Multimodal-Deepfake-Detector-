"""
Generate the locked Phase 11 Amendment 02 split manifest under Definition A-strict:
- Used speakers = 144 unique speakers in the 170 transcoded clips.
- Untouched speakers = 356 unique speakers.
- DEV: clips whose speakers all belong to used speakers.
- TEST: clips whose speakers all belong to untouched speakers.
- Dropped: cross-boundary clips.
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

    df170 = pd.read_csv("data/transcoded/fusion_features_transcoded.csv")
    used_speakers = set().union(*[extract_ids(c) for c in df170["clip_id"]])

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
    untouched_speakers = all_spk - used_speakers

    test_mask = meta_df["speakers"].apply(lambda s: len(s) > 0 and s.issubset(untouched_speakers))
    dev_mask = meta_df["speakers"].apply(lambda s: len(s) > 0 and s.issubset(used_speakers))

    meta_df["split"] = "dropped"
    meta_df.loc[dev_mask, "split"] = "dev"
    meta_df.loc[test_mask, "split"] = "test"

    out_csv = Path("data/manifests/phase11_split_manifest_amendment02.csv")
    manifest = meta_df[["source", "target1", "target2", "method", "category", "type", "race", "gender", "path", "split"]]
    manifest.to_csv(out_csv, index=False)
    print(f"Saved Amendment 02 split manifest to: {out_csv}")
    print(manifest["split"].value_counts())

if __name__ == "__main__":
    main()
