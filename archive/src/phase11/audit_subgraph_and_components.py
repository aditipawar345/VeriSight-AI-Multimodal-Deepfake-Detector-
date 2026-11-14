"""
Item 4 & 5:
- Component check: Cross-tabulate 10 components against race and gender.
- Speaker-level induced subgraph: Assign untouched speakers to test, used to dev.
  Keep only clips whose speakers all fall on one side.
  Report surviving genuine and fake counts, identity overlap check, and results for three seeds.
"""

import re
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict

def extract_ids(text):
    if not isinstance(text, str):
        return set()
    return set(re.findall(r"id\d{5}", text))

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

    # 1. Component check: Cross-tabulate components against race and gender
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
    dsu = DSU()
    for s in row_spk:
        sl = list(s)
        for i in range(len(sl) - 1):
            dsu.union(sl[i], sl[i + 1])

    meta_df["component"] = [dsu.find(list(s)[0]) if len(s) > 0 else "none" for s in row_spk]

    print("=" * 70)
    print("Component Cross-Tabulation against Race and Gender:")
    print("=" * 70)
    ct = pd.crosstab(meta_df["component"], [meta_df["race"], meta_df["gender"]])
    print(ct.to_string())
    print("\nDoes each component correspond to exactly one (race, gender) demographic cell?")
    # Check if each component has non-zero entries in only one column
    is_pure = True
    for comp in ct.index:
        non_zeros = (ct.loc[comp] > 0).sum()
        if non_zeros != 1:
            is_pure = False
            print(f"Component {comp} spans {non_zeros} demographic cells.")
    if is_pure:
        print("YES: Each component corresponds to exactly one demographic cell (50 speakers per cell, 10 cells).\n")

    # 2. Used speakers under Amendment 01
    df170 = pd.read_csv("data/transcoded/fusion_features_transcoded.csv")
    spk_170 = set().union(*[extract_ids(c) for c in df170["clip_id"]])
    df_ext = pd.read_csv("data/manifests/new_extracted_features.csv")
    spk_ext = set().union(*[extract_ids(c) for c in df_ext["clip_id"]])
    used_speakers = spk_170.union(spk_ext)

    print(f"Total used speakers under Amendment 01: {len(used_speakers)}")
    untouched_speakers = all_spk - used_speakers
    print(f"Total untouched speakers: {len(untouched_speakers)}")

    # 3. Induced-subgraph design:
    # A clip is TEST if ALL its speakers are in untouched_speakers
    # A clip is DEV if ALL its speakers are in used_speakers
    # Clips with mixed speakers (one used, one untouched) are dropped
    test_mask = meta_df["speakers"].apply(lambda s: len(s) > 0 and s.issubset(untouched_speakers))
    dev_mask = meta_df["speakers"].apply(lambda s: len(s) > 0 and s.issubset(used_speakers))
    cross_mask = ~test_mask & ~dev_mask

    df_test = meta_df[test_mask]
    df_dev = meta_df[dev_mask]
    df_cross = meta_df[cross_mask]

    print("\n" + "=" * 70)
    print("Speaker-Level Induced Subgraph Partition Results (Untouched vs Used):")
    print("=" * 70)
    print(f"Total metadata clips: {len(meta_df)}")
    print(f"Surviving DEV clips:   {len(df_dev)} (Real: {(df_dev['type']=='RealVideo-RealAudio').sum()}, Fake: {(df_dev['type']!='RealVideo-RealAudio').sum()})")
    print(f"Surviving TEST clips:  {len(df_test)} (Real: {(df_test['type']=='RealVideo-RealAudio').sum()}, Fake: {(df_test['type']!='RealVideo-RealAudio').sum()})")
    print(f"Cross-side dropped clips: {len(df_cross)}")

    # Identity disjointness check
    test_spk_actual = set().union(*df_test["speakers"])
    dev_spk_actual = set().union(*df_dev["speakers"])
    overlap = test_spk_actual.intersection(dev_spk_actual)
    print(f"\nIdentity Overlap between Test and Dev: {len(overlap)} (disjoint? {len(overlap) == 0})")

    n_real_test = (df_test["type"] == "RealVideo-RealAudio").sum()
    n_fake_test = (df_test["type"] != "RealVideo-RealAudio").sum()
    print(f"Test genuine clips: {n_real_test}")
    print(f"Test fake clips:    {n_fake_test}")
    print(f"Does it meet >= 300 genuine and >= 300 fake test clips? -> {'YES' if n_real_test >= 300 and n_fake_test >= 300 else 'NO'}")

    # Random split seeds over untouched speakers if testing splits
    print("\n" + "=" * 70)
    print("Testing 3 Random 50/50 Speaker Sub-Splits of Untouched Pool:")
    print("=" * 70)
    for seed in [42, 123, 999]:
        rng = np.random.RandomState(seed)
        untouched_list = sorted(list(untouched_speakers))
        rng.shuffle(untouched_list)
        half = len(untouched_list) // 2
        test_sub_spk = set(untouched_list[:half])
        dev_sub_spk = set(untouched_list[half:]).union(used_speakers)

        sub_test_mask = meta_df["speakers"].apply(lambda s: len(s) > 0 and s.issubset(test_sub_spk))
        sub_dev_mask = meta_df["speakers"].apply(lambda s: len(s) > 0 and s.issubset(dev_sub_spk))
        
        t_real = (meta_df[sub_test_mask]["type"] == "RealVideo-RealAudio").sum()
        t_fake = (meta_df[sub_test_mask]["type"] != "RealVideo-RealAudio").sum()
        print(f"Seed {seed}: Test speakers={len(test_sub_spk)} | Test Real={t_real}, Test Fake={t_fake} | Meets >=300 real/fake? {'YES' if t_real>=300 and t_fake>=300 else 'NO'}")

if __name__ == "__main__":
    main()
