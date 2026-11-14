"""
Phase 7, Item 5: Production Smoke Tests (unittest version).

Runs predict() end-to-end on:
  - 3 clips from FakeAVCeleb (real, audio fake, video fake)
  - 3 clips from CelebV-HQ (modern real)
  - 3 clips from TalkingHeadBench (modern fake)
  - Edge cases:
      * Silent audio track
      * Corrupted / empty video file
Asserts:
  - Valid structured output schema returned
  - Verdict is one of {"likely_fake", "likely_real", "inconclusive"}
  - No uncaught exceptions
  - Latency is under 60 seconds per clip on CPU
"""

import os
import time
import unittest
import pandas as pd
import numpy as np
import cv2

from src.pipeline.predict import predict

MANIFEST_PATH = "data/transcoded/transcoded_manifest.csv"

CORPUS_CLIPS = [
    "RVrRA_Caucasian_(American)_men_id04073_00021",
    "FVfAu_African_women_id03569_00065_id00220_WlHLlTQKj8g_faceswap_id01178_wavtolip",
    "FVfAu_Asian_(East)_men_id00056_00028_id05743_Fjri4MXHXWY_id08613_wavtolip",
    "ModernReal_CelebVHQ_ENcnL_wtU1w_3",
    "ModernReal_CelebVHQ_vMJwHwQ1Egw_60",
    "ModernReal_CelebVHQ_GbMpvC1Y2xA_168_0",
    "ModernFake_Hallo2_01247--AcvWJ8bgA8w_3--Hallo2",
    "ModernFake_AniPortraitAudio_43187--jypAc6XYFfA_1--AniPortraitAudio",
    "ModernFake_AniPortraitAudio_45525--up1wTd5shfc_6--AniPortraitAudio"
]

class TestProductionSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest_df = pd.read_csv(MANIFEST_PATH).set_index("clip_id")

    def _run_smoke_clip(self, clip_id):
        path = self.manifest_df.loc[clip_id, "transcoded_path"]
        self.assertTrue(os.path.exists(path), f"Video missing: {path}")

        t0 = time.time()
        res = predict(path)
        latency = time.time() - t0

        self.assertIsInstance(res, dict)
        self.assertIn(res["verdict"], {"likely_fake", "likely_real", "inconclusive"})
        self.assertGreaterEqual(res["p_fake"], 0.0)
        self.assertLessEqual(res["p_fake"], 1.0)
        self.assertIn("reliability", res)
        self.assertIn("reasons", res)
        self.assertIn("per_modality_scores", res)
        self.assertIn("timings_s", res)
        self.assertLess(latency, 60.0, f"Inference took {latency:.1f}s (>60s limit)")

    def test_corpus_clip_0(self): self._run_smoke_clip(CORPUS_CLIPS[0])
    def test_corpus_clip_1(self): self._run_smoke_clip(CORPUS_CLIPS[1])
    def test_corpus_clip_2(self): self._run_smoke_clip(CORPUS_CLIPS[2])
    def test_corpus_clip_3(self): self._run_smoke_clip(CORPUS_CLIPS[3])
    def test_corpus_clip_4(self): self._run_smoke_clip(CORPUS_CLIPS[4])
    def test_corpus_clip_5(self): self._run_smoke_clip(CORPUS_CLIPS[5])
    def test_corpus_clip_6(self): self._run_smoke_clip(CORPUS_CLIPS[6])
    def test_corpus_clip_7(self): self._run_smoke_clip(CORPUS_CLIPS[7])
    def test_corpus_clip_8(self): self._run_smoke_clip(CORPUS_CLIPS[8])

    def test_predict_silent_video(self):
        """Verify that a video without speech returns inconclusive with explicit reason."""
        test_silent_path = "tests_silent_dummy.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(test_silent_path, fourcc, 25.0, (256, 256))
        for _ in range(50):
            frame = np.zeros((256, 256, 3), dtype=np.uint8)
            out.write(frame)
        out.release()

        try:
            res = predict(test_silent_path)
            self.assertEqual(res["verdict"], "inconclusive")
            self.assertFalse(res["reliability"]["is_reliable"])
            self.assertTrue(any("speech" in r.lower() or "face" in r.lower() for r in res["reasons"]))
        finally:
            if os.path.exists(test_silent_path):
                os.remove(test_silent_path)

    def test_predict_corrupt_file(self):
        """Verify that a corrupted or empty file raises ValueError instead of unhandled crash."""
        test_corrupt_path = "tests_corrupt_dummy.mp4"
        with open(test_corrupt_path, "wb") as f:
            f.write(b"NOT A REAL VIDEO DATA")

        try:
            with self.assertRaises((ValueError, RuntimeError)):
                predict(test_corrupt_path)
        finally:
            if os.path.exists(test_corrupt_path):
                os.remove(test_corrupt_path)

if __name__ == "__main__":
    unittest.main()
