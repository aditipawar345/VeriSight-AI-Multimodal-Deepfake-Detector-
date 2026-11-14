"""
test_golden.py - Golden regression test against frozen outputs.

Runs analysis on the first three clip IDs in transcoded_manifest.csv sorted by clip_id.
Compares reports with frozen copies in tests/golden/, ignoring timestamp and runtime fields.
"""

import os
import json
import hashlib
import unittest
from pathlib import Path
import pandas as pd

from src.pipeline.predict import predict

MANIFEST_PATH = Path("data/transcoded/transcoded_manifest.csv")
GOLDEN_DIR = Path("tests/golden")
IGNORED_FIELDS = {"timings_s", "runtime", "timestamp"}


class TestGolden(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assertTrue(MANIFEST_PATH.exists(), f"Manifest missing: {MANIFEST_PATH}")
        df = pd.read_csv(MANIFEST_PATH)
        cls.clips = df.sort_values("clip_id").reset_index(drop=True).head(3)
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    def _strip_runtime_fields(self, data: dict) -> dict:
        """Strip runtime and timing fields recursively if needed."""
        return {
            k: v for k, v in data.items()
            if k not in IGNORED_FIELDS and not k.endswith("_s")
        }

    def test_golden_clips(self):
        for idx, row in self.clips.iterrows():
            clip_id = row["clip_id"]
            transcoded_path = row["transcoded_path"]
            self.assertTrue(os.path.exists(transcoded_path), f"Video missing: {transcoded_path}")

            # Run inference
            raw_res = predict(transcoded_path)
            clean_res = self._strip_runtime_fields(raw_res)

            golden_path = GOLDEN_DIR / f"{clip_id}.json"

            if not golden_path.exists():
                # Missing: create and report SHA-256
                content = json.dumps(clean_res, indent=2, sort_keys=True) + "\n"
                with open(golden_path, "w", encoding="utf-8") as f:
                    f.write(content)
                sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
                print(f"[GOLDEN CREATED] {clip_id}.json | SHA-256: {sha}")
            else:
                # Existing: load and assert equality
                with open(golden_path, "r", encoding="utf-8") as f:
                    golden_data = json.load(f)

                golden_clean = self._strip_runtime_fields(golden_data)

                # High-level verdict and probability checks
                self.assertEqual(clean_res["verdict"], golden_clean["verdict"], f"Verdict mismatch on {clip_id}")
                self.assertAlmostEqual(clean_res["p_fake"], golden_clean["p_fake"], places=4, msg=f"Score mismatch on {clip_id}")

                # Check reliability
                self.assertEqual(clean_res["reliability"], golden_clean["reliability"], f"Reliability mismatch on {clip_id}")

                # Check feature vector parity
                self.assertEqual(len(clean_res["feature_vector"]), len(golden_clean["feature_vector"]))
                for a, b in zip(clean_res["feature_vector"], golden_clean["feature_vector"]):
                    self.assertAlmostEqual(a, b, places=4)


if __name__ == "__main__":
    unittest.main()
