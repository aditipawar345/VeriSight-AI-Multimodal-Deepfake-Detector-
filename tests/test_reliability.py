"""
test_reliability.py - Reliability audit and gating verification.

Creates a silent clip and a no-face clip using ffmpeg, recording the exact commands.
Asserts:
  - Silent clip returns Cannot assess with reason matching 'no speech'
  - No-face clip returns Cannot assess with reason matching 'face tracking'
"""

import os
import shutil
import tempfile
import unittest
import subprocess
from pathlib import Path
import pandas as pd
import imageio_ffmpeg

from src.pipeline.predict import predict

# Recorded FFmpeg Commands:
#
# 1. Silent Clip with Visible Face:
#    ffmpeg -y -i <source_clip> -f lavfi -i anullsrc=channel_layout=mono:sample_rate=16000 \
#           -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -t 5 -shortest <output_silent.mp4>
#
# 2. No-Face Clip with Audible Speech:
#    ffmpeg -y -f lavfi -i color=c=black:s=256x256:r=25:d=5 -i <source_clip> \
#           -map 0:v:0 -map 1:a:0 -c:v libx264 -c:a aac -t 5 -shortest <output_no_face.mp4>


class TestReliability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cls.assertTrue(os.path.exists(cls.ffmpeg_exe), f"FFmpeg not found: {cls.ffmpeg_exe}")

        manifest_path = Path("data/transcoded/transcoded_manifest.csv")
        cls.assertTrue(manifest_path.exists(), f"Manifest missing: {manifest_path}")
        df = pd.read_csv(manifest_path)
        cls.source_clip = df.sort_values("clip_id").iloc[0]["transcoded_path"]
        cls.assertTrue(Path(cls.source_clip).exists(), f"Source clip missing: {cls.source_clip}")

        cls.temp_dir = tempfile.mkdtemp(prefix="test_reliability_")
        cls.silent_clip_path = os.path.join(cls.temp_dir, "silent_face.mp4")
        cls.no_face_clip_path = os.path.join(cls.temp_dir, "no_face_speech.mp4")

        # 1. Create silent clip with face
        cls.cmd_silent = [
            cls.ffmpeg_exe, "-y",
            "-i", cls.source_clip,
            "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=16000",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac",
            "-t", "5", "-shortest", cls.silent_clip_path
        ]
        subprocess.run(cls.cmd_silent, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # 2. Create no-face clip with speech
        cls.cmd_no_face = [
            cls.ffmpeg_exe, "-y",
            "-f", "lavfi", "-i", "color=c=black:s=256x256:r=25:d=5",
            "-i", cls.source_clip,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-c:a", "aac",
            "-t", "5", "-shortest", cls.no_face_clip_path
        ]
        subprocess.run(cls.cmd_no_face, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_silent_clip_returns_cannot_assess_no_speech(self):
        """A silent clip must return Cannot assess with reason containing 'no speech'."""
        res = predict(self.silent_clip_path)

        self.assertEqual(res["verdict"], "cannot_assess")
        self.assertFalse(res["reliability"]["is_reliable"])
        self.assertTrue(
            any("no speech" in r.lower() for r in res["reasons"]),
            f"Expected 'no speech' in reasons, got: {res['reasons']}"
        )

    def test_no_face_clip_returns_cannot_assess_face_tracking(self):
        """A clip without visible face must return Cannot assess with reason containing 'face tracking'."""
        res = predict(self.no_face_clip_path)

        self.assertEqual(res["verdict"], "cannot_assess")
        self.assertFalse(res["reliability"]["is_reliable"])
        self.assertTrue(
            any("face tracking" in r.lower() for r in res["reasons"]),
            f"Expected 'face tracking' in reasons, got: {res['reasons']}"
        )


if __name__ == "__main__":
    unittest.main()
