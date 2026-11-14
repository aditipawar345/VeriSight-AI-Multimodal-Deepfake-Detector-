import re
import pandas as pd
from collections import Counter

def extract_ids(text):
    if not isinstance(text, str):
        return set()
    return set(re.findall(r"id\d{5}", text))

def main():
    meta_df = pd.read_csv("data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/meta_data.csv")
    df170 = pd.read_csv("data/transcoded/fusion_features_transcoded.csv")
    spk_170 = set().union(*[extract_ids(c) for c in df170["clip_id"]])

    demo_speakers = {}
    for idx, row in meta_df.iterrows():
        demo = f"{row['race']} / {row['gender']}"
        s = set()
        for col in ["source", "target1", "target2"]:
            val = str(row[col]) if pd.notna(row[col]) else ""
            s.update(extract_ids(val))
        s.update(extract_ids(str(row["path"])))
        for spk in s:
            demo_speakers[spk] = demo

    used_per_demo = Counter()
    for spk in spk_170:
        used_per_demo[demo_speakers.get(spk, "unknown")] += 1

    print("=" * 80)
    print("Used Speakers (170 set, Definition A-strict) Per Demographic Component:")
    print("=" * 80)
    for demo, count in sorted(used_per_demo.items()):
        print(f"  {demo:<35}: {count:2d} / 50 speakers used (Untouched = {50 - count:2d})")
    print(f"Total used speakers across all 10 components: {sum(used_per_demo.values())}")
    print("=" * 80)

if __name__ == "__main__":
    main()
