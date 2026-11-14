"""
Audit touched speakers strictly under Amendment 01:
- 170-clip set (training, validation, testing, thresholding, metrics)
- Control A (30 double-processed clips evaluated)
- 20 hash-check files
- Extracted subset of 480 candidates (data/manifests/new_extracted_features.csv)
"""

import re
import pandas as pd
from pathlib import Path

def extract_ids(text):
    if not isinstance(text, str):
        return set()
    return set(re.findall(r"id\d{5}", text))

def main():
    # 1. 170-clip set
    df170 = pd.read_csv("data/transcoded/fusion_features_transcoded.csv")
    spk_170 = set()
    for cid in df170["clip_id"]:
        spk_170.update(extract_ids(cid))
    print(f"1. 170-clip transcoded set: {len(df170)} clips -> {len(spk_170)} unique speakers")

    # 2. Control A (30 clips)
    df_ctrl_a = pd.read_csv("results/phase8/second_encode_sensitivity.csv")
    spk_ctrl_a = set()
    for cid in df_ctrl_a["clip_id"]:
        spk_ctrl_a.update(extract_ids(cid))
    print(f"2. Control A: {len(df_ctrl_a)} clips -> {len(spk_ctrl_a)} unique speakers (all in 170? {spk_ctrl_a.issubset(spk_170)})")

    # 3. Extracted subset of 480 candidates (new_extracted_features.csv)
    df_ext = pd.read_csv("data/manifests/new_extracted_features.csv")
    spk_ext = set()
    for cid in df_ext["clip_id"]:
        spk_ext.update(extract_ids(cid))
    print(f"3. Extracted subset of 480: {len(df_ext)} clips -> {len(spk_ext)} unique speakers")

    # Union of all genuinely 'used' speakers under Amendment 01
    used_speakers = spk_170.union(spk_ctrl_a).union(spk_ext)
    print(f"\nTotal unique used speakers under Amendment 01: {len(used_speakers)}")

    # All FakeAVCeleb speakers
    meta_df = pd.read_csv("data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/meta_data.csv")
    all_spk = set()
    for idx, row in meta_df.iterrows():
        for col in ["source", "target1", "target2"]:
            val = str(row[col]) if pd.notna(row[col]) else ""
            all_spk.update(extract_ids(val))
        all_spk.update(extract_ids(str(row["path"])))
    print(f"Total FakeAVCeleb speakers: {len(all_spk)}")

    untouched_speakers = all_spk - used_speakers
    print(f"Total untouched speakers: {len(untouched_speakers)}")

if __name__ == "__main__":
    main()
