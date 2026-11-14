"""
test_offline.py - Offline verification test.

Ensures that after models are cached, analysis completes successfully
with socket.socket patched to raise an exception preventing all network access.
"""

import socket
import unittest
from unittest.mock import patch
from pathlib import Path
import pandas as pd

from src.pipeline.predict import predict, get_loaded_models


class TestOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Warmup and ensure all models are cached
        get_loaded_models()
        manifest_path = Path("data/transcoded/transcoded_manifest.csv")
        cls.assertTrue(manifest_path.exists(), f"Manifest missing: {manifest_path}")
        df = pd.read_csv(manifest_path)
        cls.test_clip_path = df.sort_values("clip_id").iloc[0]["transcoded_path"]
        cls.assertTrue(Path(cls.test_clip_path).exists(), f"Clip not found: {cls.test_clip_path}")

    def test_offline_analysis(self):
        """Run analysis with socket.socket patched to block all network traffic."""
        def mock_socket_blocked(*args, **kwargs):
            raise OSError("Network access disabled: offline test assertion")

        with patch("socket.socket", side_effect=mock_socket_blocked):
            res = predict(self.test_clip_path)

        self.assertIsNotNone(res)
        self.assertIn("verdict", res)
        self.assertIn(res["verdict"], ["flagged", "not_flagged", "cannot_assess"])
        self.assertIn("p_fake", res)
        self.assertIsInstance(res["p_fake"], float)
        self.assertIn("reliability", res)
        self.assertTrue(res["reliability"]["is_reliable"])
        self.assertIn("disclaimer", res)


if __name__ == "__main__":
    unittest.main()
