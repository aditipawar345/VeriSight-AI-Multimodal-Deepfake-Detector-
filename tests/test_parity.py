"""
Phase 7, Item 5: Feature Extraction Parity Test (unittest version).

Verifies that the feature extraction routines used during training/auditing
produce numerically identical features (within tolerance atol=1e-3)
when compared against the saved features in data/transcoded/fusion_features_transcoded.csv.
"""

import os
import unittest
import numpy as np
import pandas as pd
from moviepy import VideoFileClip
import cv2
import csv
import librosa
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import whisper

from src.config import FACE_LANDMARKER_PATH
from src.audit.extract_transcoded_features import (
    audio_feature_names, extract_audio_features, extract_text_features,
    TEXT_FEAT_NAMES, VIDEO_HEADER, SR
)
from src.video.extract_features import LIP_LANDMARK_INDICES, compute_mar
from src.video.train_classifier import build_feature_vector, FEATURE_NAMES as VID_NAMES

PARITY_CLIPS = [
    "RVrRA_Caucasian_(American)_men_id04073_00021",
    "FVfAu_African_women_id03569_00065_id00220_WlHLlTQKj8g_faceswap_id01178_wavtolip",
    "FVfAu_Asian_(East)_men_id00056_00028_id05743_Fjri4MXHXWY_id08613_wavtolip",
    "ModernReal_CelebVHQ_ENcnL_wtU1w_3",
    "ModernFake_Hallo2_01247--AcvWJ8bgA8w_3--Hallo2"
]

class TestFeatureParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df_feat = pd.read_csv("data/transcoded/fusion_features_transcoded.csv").set_index("clip_id")
        cls.df_man = pd.read_csv("data/transcoded/transcoded_manifest.csv").set_index("clip_id")
        cls.whisper_model = whisper.load_model("base")

        base_options = mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_PATH))
        cls.options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

    def _verify_single_clip(self, clip_id):
        self.assertIn(clip_id, self.df_feat.index)
        self.assertIn(clip_id, self.df_man.index)
        path = self.df_man.loc[clip_id, "transcoded_path"]
        self.assertTrue(os.path.exists(path))

        # 1. Audio parity
        tmp_wav = f"tmp_aud_{clip_id[:8]}.wav"
        try:
            clip = VideoFileClip(path)
            clip.audio.write_audiofile(tmp_wav, logger=None)
            clip.close()

            aud_feats = np.array(extract_audio_features(tmp_wav))
            stored_aud = self.df_feat.loc[clip_id, [f"aud_{n}" for n in audio_feature_names()]].values.astype(float)
            np.testing.assert_allclose(aud_feats, stored_aud, atol=1e-3, err_msg=f"Audio mismatch on {clip_id}")

            # 2. Text parity
            audio_arr = librosa.load(tmp_wav, sr=SR, mono=True)[0].astype(np.float32)
            res_w = self.whisper_model.transcribe(audio_arr, language="en", fp16=False)
            txt_str = res_w.get("text", "").strip()
            txt_feats = np.array(extract_text_features(txt_str))
            stored_txt = self.df_feat.loc[clip_id, [f"txt_{n}" for n in TEXT_FEAT_NAMES]].values.astype(float)
            np.testing.assert_allclose(txt_feats, stored_txt, atol=1e-3, err_msg=f"Text mismatch on {clip_id}")
        finally:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)

        # 3. Video kinematics parity
        lm = mp_vision.FaceLandmarker.create_from_options(self.options)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        dt = 1000.0 / fps
        total_frames = 0
        ts = 0.0
        tmp_vid_csv = f"tmp_vid_{clip_id[:8]}.csv"

        try:
            with open(tmp_vid_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(VIDEO_HEADER)
                while cap.isOpened() and total_frames < 450:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    total_frames += 1
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res = lm.detect_for_video(img, int(ts))
                    if res.face_landmarks:
                        pts = res.face_landmarks[0]
                        mar = compute_mar(pts)
                        xs = [pts[i].x for i in LIP_LANDMARK_INDICES]
                        ys = [pts[i].y for i in LIP_LANDMARK_INDICES]
                        writer.writerow([total_frames, round(ts, 1), round(mar, 5)] + xs + ys)
                    ts += dt
            cap.release()
            lm.close()

            vid_feats = np.array(build_feature_vector(tmp_vid_csv))
            stored_vid = self.df_feat.loc[clip_id, [f"vid_{n}" for n in VID_NAMES]].values.astype(float)
            np.testing.assert_allclose(vid_feats, stored_vid, atol=1e-3, err_msg=f"Video mismatch on {clip_id}")
        finally:
            if os.path.exists(tmp_vid_csv):
                os.remove(tmp_vid_csv)

    def test_clip_1(self):
        self._verify_single_clip(PARITY_CLIPS[0])

    def test_clip_2(self):
        self._verify_single_clip(PARITY_CLIPS[1])

    def test_clip_3(self):
        self._verify_single_clip(PARITY_CLIPS[2])

    def test_clip_4(self):
        self._verify_single_clip(PARITY_CLIPS[3])

    def test_clip_5(self):
        self._verify_single_clip(PARITY_CLIPS[4])

if __name__ == "__main__":
    unittest.main()
