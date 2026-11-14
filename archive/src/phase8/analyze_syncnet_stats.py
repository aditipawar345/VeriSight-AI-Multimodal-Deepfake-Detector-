"""
Analyzes SyncNet distribution statistics and evaluates accuracy gain/loss.
"""

import pandas as pd
import numpy as np

def main():
    df = pd.read_csv("results/phase8/syncnet_transcoded_170clips.csv")
    print("=== Sync Confidence by Category & Corpus ===")
    print(df.groupby(["label", "corpus", "source_type"])["sync_confidence"].agg(["count", "mean", "std", "min", "max"]))
    print("\n=== Sync Confidence Summary by High-Level Class ===")
    print(df.groupby("label")["sync_confidence"].agg(["count", "mean", "std", "min", "max"]))

if __name__ == "__main__":
    main()
