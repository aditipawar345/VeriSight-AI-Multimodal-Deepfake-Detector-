"""
Audit identity overlap by phase:
- 170 transcoded set (Phases 6-8)
- 480 sampled draw (Task 3 candidate manifest)
"""

import re
import pandas as pd
from pathlib import Path

def extract_ids(text):
    if not isinstance(text, str):
        return set()
    return set(re.findall(r"id\d{5}", text))

def main():
    # Load 170-clip set
    p170 = Path("data/transcoded/fusion_features_transcoded.csv")
    df170 = pd.read_csv(p170)
    spk170 = set()
    for cid in df170["clip_id"]:
        spk170.update(extract_ids(cid))
    print("170-clip transcoded set unique speakers:", len(spk170))

    # Load 480 sampled draw
    p480 = Path("data/manifests/new_sampled_clips.csv")
    if p480.exists():
        df480 = pd.read_csv(p480)
        spk480 = set()
        col = "clip_id" if "clip_id" in df480.columns else "filename"
        for val in df480[col]:
            spk480.update(extract_ids(val))
        print("480 sampled manifest unique speakers:", len(spk480))
        print("Intersection between 170 and 480:", len(spk170.intersection(spk480)))
    else:
        print("480 manifest does not exist")

if __name__ == "__main__":
    main()
