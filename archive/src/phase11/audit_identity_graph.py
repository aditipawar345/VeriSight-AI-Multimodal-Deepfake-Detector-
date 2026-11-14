"""
Phase 11: Build full identity graph from all 21,566 FakeAVCeleb metadata rows.
Includes source, target1, target2, and any embedded idXXXXX tokens in paths and filenames.
Tests the induced-subgraph design across multiple speaker-split seeds.
Checks whether at least 300 genuine and 300 fake clips survive.
"""

import re
import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict

def extract_all_ids(text: str) -> set:
    if not isinstance(text, str):
        return set()
    return set(re.findall(r"id\d{5}", text))

class DisjointSetUnion:
    def __init__(self):
        self.parent = {}
    def find(self, i):
        if i not in self.parent:
            self.parent[i] = i
            return i
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]
    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            self.parent[root_i] = root_j

def main():
    csv_path = Path("data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/meta_data.csv")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} metadata rows.")

    # 1. Extract all speaker IDs per row
    row_speakers = []
    all_speakers = set()

    for idx, row in df.iterrows():
        spk = set()
        # From explicit columns
        for col in ["source", "target1", "target2"]:
            val = str(row[col]) if pd.notna(row[col]) else ""
            spk.update(extract_all_ids(val))
        # From path and filename
        spk.update(extract_all_ids(str(row["path"])))
        row_speakers.append(spk)
        all_speakers.update(spk)

    df["speakers"] = row_speakers
    print(f"Total unique speaker IDs across all columns and filenames: {len(all_speakers)}")

    # 2. Build DSU on speakers linked by co-occurrence in any clip
    dsu = DisjointSetUnion()
    for spk_set in row_speakers:
        spk_list = list(spk_set)
        for i in range(len(spk_list) - 1):
            dsu.union(spk_list[i], spk_list[i + 1])

    # Assign cluster to each speaker
    speaker_to_cluster = {s: dsu.find(s) for s in all_speakers}
    unique_clusters = set(speaker_to_cluster.values())
    print(f"Total connected components (clusters) of speakers: {len(unique_clusters)}")

    # Cluster sizes in terms of speakers
    cluster_spk_count = defaultdict(int)
    for s, c in speaker_to_cluster.items():
        cluster_spk_count[c] += 1

    # Map each row to its cluster
    row_clusters = []
    for spk_set in row_speakers:
        if len(spk_set) == 0:
            row_clusters.append("none")
        else:
            rep = dsu.find(list(spk_set)[0])
            row_clusters.append(rep)
    df["cluster"] = row_clusters

    # Cluster sizes in terms of clips
    clip_counts_per_cluster = df["cluster"].value_counts()
    largest_cluster = clip_counts_per_cluster.index[0]
    largest_cluster_clips = clip_counts_per_cluster.iloc[0]
    largest_cluster_share = (largest_cluster_clips / len(df)) * 100

    print(f"Largest component ID: {largest_cluster}")
    print(f"Largest component clip count: {largest_cluster_clips} clips ({largest_cluster_share:.2f}% of all clips)")
    print(f"Largest component speaker count: {cluster_spk_count[largest_cluster]} speakers")

    # Prior phase clips to exclude from test pool
    files_to_check = [
        "data/transcoded/fusion_features_transcoded.csv",
        "data/modern/fusion_features_modern.csv",
        "data/manifests/new_sampled_clips.csv",
        "data/manifests/new_extracted_features.csv"
    ]
    prior_speakers = set()
    for f in files_to_check:
        p = Path(f)
        if p.exists():
            fdf = pd.read_csv(p)
            col = "clip_id" if "clip_id" in fdf.columns else "filename"
            for val in fdf[col]:
                prior_speakers.update(extract_all_ids(str(val)))

    prior_clusters = {dsu.find(s) for s in prior_speakers if s in all_speakers}
    print(f"\nPrior phases used {len(prior_speakers)} unique speaker IDs spanning {len(prior_clusters)} clusters.")

    # 3. Test induced-subgraph design across at least three random speaker splits
    # Only clusters NOT in prior phases are eligible for the test pool
    eligible_test_clusters = [c for c in unique_clusters if c not in prior_clusters]
    print(f"Eligible test clusters completely untouched by Phases 1-10: {len(eligible_test_clusters)}")

    seeds = [42, 123, 999]
    print("\n" + "=" * 75)
    print("Testing Induced-Subgraph Design (Test clips use ONLY test speakers, Dev only Dev)")
    print("=" * 75)

    for seed in seeds:
        rng = np.random.RandomState(seed)
        shuffled_clusters = list(eligible_test_clusters)
        rng.shuffle(shuffled_clusters)

        # Allocate 50% of eligible clusters to test, 50% to dev
        n_test = len(shuffled_clusters) // 2
        test_cluster_set = set(shuffled_clusters[:n_test])
        dev_cluster_set = set(shuffled_clusters[n_test:]).union(prior_clusters)

        # In an induced subgraph design:
        # A clip is TEST if ALL its speakers belong to test_cluster_set
        # A clip is DEV if ALL its speakers belong to dev_cluster_set
        # Cross-side clips (spanning both) are strictly dropped
        test_clips = df[df["cluster"].isin(test_cluster_set)]
        dev_clips = df[df["cluster"].isin(dev_cluster_set)]

        # Verify identity-level disjointness
        test_speakers = set().union(*test_clips["speakers"])
        dev_speakers = set().union(*dev_clips["speakers"])
        overlap = test_speakers.intersection(dev_speakers)
        assert len(overlap) == 0, f"Leakage detected: {overlap}"

        n_real_test = (test_clips["type"] == "RealVideo-RealAudio").sum()
        n_fake_test = (test_clips["type"] != "RealVideo-RealAudio").sum()
        n_real_dev = (dev_clips["type"] == "RealVideo-RealAudio").sum()
        n_fake_dev = (dev_clips["type"] != "RealVideo-RealAudio").sum()

        print(f"Seed {seed}:")
        print(f"  Test clusters: {len(test_cluster_set)}, Dev clusters: {len(dev_cluster_set)}")
        print(f"  Test speakers: {len(test_speakers)}, Dev speakers: {len(dev_speakers)}")
        print(f"  Identity overlap: {len(overlap)} (strictly disjoint at identity level)")
        print(f"  Surviving TEST clips -> Real: {n_real_test}, Fake: {n_fake_test} (Total: {len(test_clips)})")
        print(f"  Surviving DEV clips  -> Real: {n_real_dev}, Fake: {n_fake_dev} (Total: {len(dev_clips)})")
        print(f"  Meets >= 300 Real & >= 300 Fake Test Criterion? -> {'YES' if n_real_test >= 300 and n_fake_test >= 300 else 'NO'}")
        print("-" * 75)

if __name__ == "__main__":
    main()
