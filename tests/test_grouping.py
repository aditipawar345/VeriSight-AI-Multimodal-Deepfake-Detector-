"""
Unit test for single canonical grouping implementation on the 170-clip set.
Asserts:
- 146 clusters
- largest cluster: 5 clips
- 40 clips in multi-clip clusters
- top-5 cluster share: 18 clips
"""

import unittest
from pathlib import Path
from collections import Counter
import pandas as pd
from src.analysis.grouping import union_groups

class TestGrouping(unittest.TestCase):
    def test_phase8_170_clips_grouping(self):
        csv_path = Path("data/transcoded/fusion_features_transcoded.csv")
        self.assertTrue(csv_path.exists(), f"Missing required file: {csv_path}")

        df = pd.read_csv(csv_path)
        self.assertEqual(len(df), 170, f"Expected 170 clips, got {len(df)}")

        groups = union_groups(df["clip_id"].values, df["corpus"].values)
        self.assertEqual(len(groups), 170)

        counts = Counter(groups)
        n_clusters = len(counts)
        largest = max(counts.values())
        multi_clip_clips = sum(c for c in counts.values() if c > 1)
        top5_share = sum(sorted(counts.values(), reverse=True)[:5])

        self.assertEqual(n_clusters, 146, f"Expected 146 clusters, got {n_clusters}")
        self.assertEqual(largest, 5, f"Expected largest cluster 5, got {largest}")
        self.assertEqual(multi_clip_clips, 40, f"Expected 40 clips in multi-clip clusters, got {multi_clip_clips}")
        self.assertEqual(top5_share, 18, f"Expected top-5 cluster share 18, got {top5_share}")

if __name__ == "__main__":
    unittest.main()
