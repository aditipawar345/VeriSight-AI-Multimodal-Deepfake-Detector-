import pandas as pd
from pathlib import Path

# Load prior phase manifests and features
files_to_check = [
    "data/transcoded/fusion_features_transcoded.csv",
    "data/modern/fusion_features_modern.csv",
    "data/manifests/new_sampled_clips.csv",
    "data/manifests/new_extracted_features.csv"
]

all_prior_clips = set()
for f in files_to_check:
    p = Path(f)
    if p.exists():
        df = pd.read_csv(p)
        if "clip_id" in df.columns:
            all_prior_clips.update(df["clip_id"].astype(str))
        elif "filename" in df.columns:
            all_prior_clips.update(df["filename"].astype(str))

print("Total prior unique clip identifiers:", len(all_prior_clips))
