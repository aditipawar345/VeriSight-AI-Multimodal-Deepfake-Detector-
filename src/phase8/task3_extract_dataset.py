"""
Phase 8 — Task 3: In-Place Transcoding & Feature Extraction Pipeline.

Processes the 480 sampled clips through normalize_video() from Phase 7,
extracts all 48 multimodal features (32 audio + 8 video MAR kinematics + 8 Whisper text),
and saves results incrementally per clip to support resuming after interruption.
"""

import os
import sys
import re
import csv
import time
import json
import tempfile
import cv2
import librosa
import numpy as np
import pandas as pd
from pathlib import Path
from moviepy import VideoFileClip
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import whisper

from src.pipeline.preprocess import normalize_video
from src.config import FACE_LANDMARKER_PATH
from src.video.extract_features import LIP_LANDMARK_INDICES, compute_mar
from src.video.train_classifier import build_feature_vector, FEATURE_NAMES as VID_NAMES
from src.audit.extract_transcoded_features import (
    audio_feature_names, extract_audio_features, extract_text_features,
    TEXT_FEAT_NAMES, VIDEO_HEADER, SR
)

ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLED_CSV = ROOT / "data/manifests/new_sampled_clips.csv"
OUT_FEAT_CSV = ROOT / "data/manifests/new_extracted_features.csv"
OUT_TRANS_DIR = ROOT / "data/transcoded/task3_new"
OUT_TRANS_DIR.mkdir(parents=True, exist_ok=True)

# Build feature columns list
AUD_COLS = [f"aud_{name}" for name in audio_feature_names()]
VID_COLS = [f"vid_{name}" for name in VID_NAMES]
TXT_COLS = [f"txt_{name}" for name in TEXT_FEAT_NAMES]
ALL_FEAT_COLS = AUD_COLS + VID_COLS + TXT_COLS

CSV_HEADER = [
    "clip_id", "source_path", "transcoded_path", "label", "fake_type", "corpus",
    "ethnicity", "gender", "duration_s", "face_coverage"
] + ALL_FEAT_COLS

def extract_demographics(clip_id):
    # Format e.g.: RVrRA_African_men_id01076_00005
    parts = clip_id.split("_")
    ethnicity = parts[1] if len(parts) > 1 else "Unknown"
    gender = parts[2] if len(parts) > 2 else "Unknown"
    return ethnicity, gender

def main():
    print("=" * 65)
    print("TASK 3: IN-PLACE TRANSCODING & RESUMABLE FEATURE EXTRACTION")
    print("=" * 65)

    if not SAMPLED_CSV.exists():
        print(f"Error: {SAMPLED_CSV} missing.")
        sys.exit(1)

    df_samples = pd.read_csv(SAMPLED_CSV)
    print(f"Total sampled clips to process: {len(df_samples)}")

    # Check already processed clips
    processed_cids = set()
    if OUT_FEAT_CSV.exists():
        df_done = pd.read_csv(OUT_FEAT_CSV)
        processed_cids = set(df_done["clip_id"].tolist())
        print(f"Found existing progress: {len(processed_cids)} clips already extracted. Resuming...")
    else:
        with open(OUT_FEAT_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)

    clips_to_process = df_samples[~df_samples["clip_id"].isin(processed_cids)].to_dict("records")
    print(f"Remaining clips to extract: {len(clips_to_process)}")

    if len(clips_to_process) == 0:
        print("All clips already processed! Exiting.")
        return

    # Initialize models once
    print("\nInitializing Whisper and MediaPipe models...")
    whisper_model = whisper.load_model("base")
    base_options = mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_PATH))
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    print("Models initialized successfully.")

    t_start = time.time()
    for idx, row in enumerate(clips_to_process, 1):
        cid = row["clip_id"]
        src_path = row["source_path"]
        ftype = row["fake_type"]
        lbl = "real" if ftype == "RealVideo-RealAudio" else "fake"
        eth, gen = extract_demographics(cid)

        trans_mp4 = str(OUT_TRANS_DIR / f"{cid}.mp4")
        t0 = time.time()

        try:
            # 1. Transcode / Normalize video in-place
            normalize_video(src_path, trans_mp4)

            # 2. Audio extraction
            wav_path = str(OUT_TRANS_DIR / f"{cid}_tmp.wav")
            has_audio = False
            duration_s = 0.0
            try:
                clip = VideoFileClip(trans_mp4)
                duration_s = float(clip.duration) if clip.duration else 0.0
                if clip.audio is not None:
                    clip.audio.write_audiofile(wav_path, logger=None)
                    has_audio = os.path.exists(wav_path) and os.path.getsize(wav_path) > 1000
                clip.close()
            except Exception:
                duration_s = 0.0

            aud_feats = None
            if has_audio:
                aud_feats = extract_audio_features(wav_path)
            if aud_feats is None:
                aud_feats = [0.0] * len(AUD_COLS)

            # 3. Whisper NLP
            txt_feats = [0.0] * len(TXT_COLS)
            if has_audio:
                try:
                    audio_arr = librosa.load(wav_path, sr=SR, mono=True)[0].astype(np.float32)
                    res_w = whisper_model.transcribe(audio_arr, language="en", fp16=False)
                    t_str = res_w.get("text", "").strip()
                    if t_str:
                        txt_feats = extract_text_features(t_str)
                except Exception:
                    pass

            if os.path.exists(wav_path):
                os.remove(wav_path)

            # 4. Video kinematics
            lm = mp_vision.FaceLandmarker.create_from_options(options)
            cap = cv2.VideoCapture(trans_mp4)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            dt = 1000.0 / fps
            total_frames = 0
            frames_with_face = 0
            ts = 0.0
            tmp_vid_csv = str(OUT_TRANS_DIR / f"{cid}_tmp_vid.csv")

            with open(tmp_vid_csv, "w", newline="") as vf:
                writer = csv.writer(vf)
                writer.writerow(VIDEO_HEADER)
                while cap.isOpened() and total_frames < 450:
                    ret, frame = cap.read()
                    if not ret: break
                    total_frames += 1
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res = lm.detect_for_video(img, int(ts))
                    if res.face_landmarks:
                        frames_with_face += 1
                        pts = res.face_landmarks[0]
                        mar = compute_mar(pts)
                        xs = [pts[i].x for i in LIP_LANDMARK_INDICES]
                        ys = [pts[i].y for i in LIP_LANDMARK_INDICES]
                        writer.writerow([total_frames, round(ts, 1), round(mar, 5)] + xs + ys)
                    ts += dt
            cap.release()
            lm.close()

            face_cov = frames_with_face / total_frames if total_frames > 0 else 0.0
            vid_feats = build_feature_vector(tmp_vid_csv)
            if vid_feats is None:
                vid_feats = [0.0] * len(VID_COLS)

            if os.path.exists(tmp_vid_csv):
                os.remove(tmp_vid_csv)

            # Append row to CSV
            out_row = [
                cid, src_path, trans_mp4, lbl, ftype, "FakeAVCeleb",
                eth, gen, round(duration_s, 2), round(face_cov, 4)
            ] + [round(v, 6) for v in aud_feats] + [round(v, 6) for v in vid_feats] + [round(v, 6) for v in txt_feats]

            with open(OUT_FEAT_CSV, "a", newline="", encoding="utf-8") as out_f:
                writer = csv.writer(out_f)
                writer.writerow(out_row)

            elapsed = time.time() - t0
            tot_elapsed = time.time() - t_start
            rate = idx / tot_elapsed
            eta_m = (len(clips_to_process) - idx) / rate / 60.0 if rate > 0 else 0.0
            if idx % 10 == 0 or idx == 1:
                print(f"[{idx}/{len(clips_to_process)}] {cid} -> {elapsed:.1f}s (Total: {tot_elapsed/60:.1f}m, ETA: {eta_m:.1f}m)")

        except Exception as e:
            print(f"ERROR on {cid}: {e}")

    print("\nTASK 3 EXTRACTION COMPLETE.")

if __name__ == "__main__":
    main()
