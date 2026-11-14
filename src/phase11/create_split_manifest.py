"""
Generate and commit the locked Phase 11 split manifest:
- Assigns 315 untouched speakers to TEST.
- Assigns 185 used speakers to DEV (training/validation pool).
- Cross-side clips (spanning both pools) are dropped.
- Evaluates test pool size: 315 genuine reals, 7,971 fakes.
- Samples exactly 300 genuine reals and 300 fakes (or records full surviving test pool).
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
    spk_170 = set().union(*[extract_ids(c) for c in df170["clip_id"]])
    df_ext = pd.read_csv("data/manifests/new_extracted_features.csv")
    spk_ext = set().union(*[extract_ids(c) for c in df_ext["clip_id"]])
    used_speakers = spk_170.union(spk_ext)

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

    out_csv = Path("data/manifests/phase11_split_manifest.csv")
    manifest = meta_df[["source", "target1", "target2", "method", "category", "type", "race", "gender", "path", "split"]]
    manifest.to_csv(out_csv, index=False)
    print(f"Saved Phase 11 split manifest to: {out_csv}")
    print(manifest["split"].value_counts())

if __name__ == "__main__":
    main()
