"""
Vocabulary Enforcement Tests.

Searches UI templates, API responses, and exported text for whole words:
  fake, real, genuine, authentic, deepfake, verified, evidence,
  accurate, reliable, generalises, detects, production-ready
(case-insensitive) and fails on any match.
"""

import os
import re
import json
import unittest
from pathlib import Path

FORBIDDEN_WORDS = [
    "fake",
    "real",
    "genuine",
    "authentic",
    "deepfake",
    "verified",
    "evidence",
    "accurate",
    "reliable",
    "generalises",
    "detects",
    "production-ready"
]

def check_text_for_forbidden_words(text: str):
    """
    Find whole-word case-insensitive matches for forbidden words.
    Returns a list of (word, matched_str).
    """
    found = []
    for word in FORBIDDEN_WORDS:
        # For hyphenated words like production-ready, match with exact boundary
        pattern = r"\b" + re.escape(word) + r"\b"
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            found.extend([(word, m) for m in matches])
    return found


class TestVocabulary(unittest.TestCase):
    def test_ui_template_vocabulary(self):
        """Verify src/api/app.py contains no forbidden whole words."""
        app_path = Path("src/api/app.py")
        self.assertTrue(app_path.exists(), f"File missing: {app_path}")
        with open(app_path, "r", encoding="utf-8") as f:
            content = f.read()

        matches = check_text_for_forbidden_words(content)
        self.assertEqual(
            matches,
            [],
            f"Forbidden vocabulary found in src/api/app.py: {matches}"
        )

    def test_api_code_vocabulary(self):
        """Verify src/api/main.py contains no forbidden whole words."""
        main_path = Path("src/api/main.py")
        self.assertTrue(main_path.exists(), f"File missing: {main_path}")
        with open(main_path, "r", encoding="utf-8") as f:
            content = f.read()

        matches = check_text_for_forbidden_words(content)
        self.assertEqual(
            matches,
            [],
            f"Forbidden vocabulary found in src/api/main.py: {matches}"
        )

    def test_health_response_vocabulary(self):
        """Verify health check response schema contains no forbidden whole words."""
        from src.api.main import health
        resp = health()
        serialized = json.dumps(resp)
        matches = check_text_for_forbidden_words(serialized)
        self.assertEqual(
            matches,
            [],
            f"Forbidden vocabulary found in health response: {matches}"
        )

    def test_predict_response_vocabulary(self):
        """Verify predict structured response contains no forbidden whole words."""
        sample_video = "data/transcoded/FakeAVCeleb/real/RVrRA_Caucasian_(American)_men_id04073_00021.mp4"
        self.assertTrue(os.path.exists(sample_video), f"Sample clip missing: {sample_video}")

        from src.pipeline.predict import predict
        res = predict(sample_video)
        serialized = json.dumps(res)
        matches = check_text_for_forbidden_words(serialized)
        self.assertEqual(
            matches,
            [],
            f"Forbidden vocabulary found in predict() response: {matches}"
        )

    def test_cannot_assess_response_vocabulary(self):
        """Verify cannot_assess response reasons contain no forbidden whole words."""
        # Dummy cannot_assess test output
        from src.pipeline.predict import predict
        import numpy as np
        import cv2

        dummy_path = "tests_vocab_dummy.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(dummy_path, fourcc, 25.0, (256, 256))
        for _ in range(25):
            frame = np.zeros((256, 256, 3), dtype=np.uint8)
            out.write(frame)
        out.release()

        try:
            res = predict(dummy_path)
            self.assertEqual(res["verdict"], "cannot_assess")
            serialized = json.dumps(res)
            matches = check_text_for_forbidden_words(serialized)
            self.assertEqual(
                matches,
                [],
                f"Forbidden vocabulary found in cannot_assess response: {matches}"
            )
        finally:
            if os.path.exists(dummy_path):
                os.remove(dummy_path)


if __name__ == "__main__":
    unittest.main()
