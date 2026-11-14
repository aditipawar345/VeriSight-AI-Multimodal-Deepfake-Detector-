"""
test_api.py - FastAPI Endpoint & Temp File Cleanup Verification.

POSTs one video clip to /predict via TestClient.
Validates the response schema and verifies no temporary files or directories remain.
"""

import os
import glob
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app

REQUIRED_SCHEMA_KEYS = {
    "verdict", "p_fake", "per_modality_scores", "reliability",
    "reasons", "transcript", "features", "model_version", "disclaimer"
}

ALLOWED_VERDICTS = {"flagged", "not_flagged", "cannot_assess"}

EXPECTED_DISCLAIMER = (
    "This shows what the model used, not what is true about this video. "
    "Not checked: audio-visual sync, generator identity, image-only edits, "
    "footage without a visible speaking face."
)


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        manifest_path = Path("data/transcoded/transcoded_manifest.csv")
        cls.assertTrue(manifest_path.exists(), f"Manifest missing: {manifest_path}")
        df = pd.read_csv(manifest_path)
        cls.test_clip_path = df.sort_values("clip_id").iloc[0]["transcoded_path"]
        cls.assertTrue(Path(cls.test_clip_path).exists(), f"Test clip missing: {cls.test_clip_path}")

    def test_predict_endpoint_and_cleanup(self):
        temp_root = tempfile.gettempdir()
        before_upload_dirs = set(glob.glob(os.path.join(temp_root, "api_upload_*")))
        before_pipeline_dirs = set(glob.glob(os.path.join(temp_root, "deepfake_pipeline_*")))

        with open(self.test_clip_path, "rb") as f:
            response = self.client.post(
                "/predict",
                files={"file": ("test_clip.mp4", f, "video/mp4")}
            )

        # 1. Check HTTP status
        self.assertEqual(response.status_code, 200, f"Expected 200 OK, got {response.status_code}: {response.text}")

        # 2. Check JSON response schema
        data = response.json()
        missing_keys = REQUIRED_SCHEMA_KEYS - set(data.keys())
        self.assertEqual(len(missing_keys), 0, f"Missing required keys in response: {missing_keys}")

        # Check verdict values
        self.assertIn(data["verdict"], ALLOWED_VERDICTS, f"Invalid verdict: {data['verdict']}")

        # Check p_fake bounds
        self.assertIsInstance(data["p_fake"], (int, float))
        self.assertGreaterEqual(data["p_fake"], 0.0)
        self.assertLessEqual(data["p_fake"], 1.0)

        # Check reliability schema
        rel = data["reliability"]
        for key in ["is_reliable", "face_tracked_ratio", "frames_analyzed", "frames_with_face", "speech_duration_s"]:
            self.assertIn(key, rel)

        # Check disclaimer matches exactly
        self.assertEqual(data["disclaimer"], EXPECTED_DISCLAIMER)

        # 3. Check temporary file cleanup
        after_upload_dirs = set(glob.glob(os.path.join(temp_root, "api_upload_*")))
        after_pipeline_dirs = set(glob.glob(os.path.join(temp_root, "deepfake_pipeline_*")))

        new_upload_dirs = after_upload_dirs - before_upload_dirs
        new_pipeline_dirs = after_pipeline_dirs - before_pipeline_dirs

        self.assertEqual(len(new_upload_dirs), 0, f"Temporary upload directories leaked: {new_upload_dirs}")
        self.assertEqual(len(new_pipeline_dirs), 0, f"Temporary pipeline directories leaked: {new_pipeline_dirs}")


if __name__ == "__main__":
    unittest.main()
