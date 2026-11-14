"""
Step 2, Part B: Re-extract identical 48-feature vectors for all 170 transcoded clips.

Pipeline:
  1. 32 Audio features: 13 MFCC means/stds, centroid mean/std, zcr mean/std, rms mean/std (librosa, mono 16kHz)
  2. 8 Video kinematic features: MAR kinematics (mean, std, min, max, range, median, diff, jitter) via MediaPipe
  3. 8 Text features: Whisper transcript statistics (word count, unique word ratio, avg word len, etc.)

Outputs:
  - data/transcoded/fusion_features_transcoded.csv (170 rows x 51 columns)
"""

import os
import sys
import csv
import math
import re
import string
import numpy as np
import librosa
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from moviepy import VideoFileClip
import whisper
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from src.video.extract_features import (
    LIP_LANDMARK_INDICES, compute_mar
)
from src.video.train_classifier import build_feature_vector, FEATURE_NAMES

MANIFEST_PATH = os.path.join("data", "transcoded", "transcoded_manifest.csv")
OUT_FEATURES_CSV = os.path.join("data", "transcoded", "fusion_features_transcoded.csv")
MODEL_PATH = os.path.join("models", "face_landmarker.task")
WORK_DIR = os.path.join("data", "transcoded", "extracted_cache")

WHISPER_MODEL = "base"
SR = 16000
MFCC_SR = 16000   # audio was transcoded to 16kHz
N_MFCC = 13

VIDEO_HEADER = (
    ["frame", "timestamp_ms", "mar"]
    + [f"lip_x_{i}" for i in range(len(LIP_LANDMARK_INDICES))]
    + [f"lip_y_{i}" for i in range(len(LIP_LANDMARK_INDICES))]
)

TEXT_FEAT_NAMES = [
    "word_count", "unique_word_ratio", "avg_word_length",
    "sentence_count", "avg_words_per_sent", "char_entropy",
    "punct_density", "digit_ratio",
]

def audio_feature_names():
    names = [f"mfcc{i}_mean" for i in range(N_MFCC)]
    names += [f"mfcc{i}_std" for i in range(N_MFCC)]
    names += ["centroid_mean", "centroid_std", "zcr_mean", "zcr_std", "rms_mean", "rms_std"]
    return names

def extract_wav(video_path, wav_path):
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)
    if os.path.exists(wav_path) and os.path.getsize(wav_path) > 100:
        return True
    try:
        clip = VideoFileClip(video_path)
        if clip.audio is None:
            clip.close()
            return False
        clip.audio.write_audiofile(wav_path, logger=None)
        clip.close()
        return True
    except Exception:
        return False

def extract_audio_features(wav_path):
    y, sr = librosa.load(wav_path, sr=MFCC_SR, mono=True)
    if len(y) == 0:
        return None
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    rms = librosa.feature.rms(y=y)[0]
    return (
        mfcc.mean(axis=1).tolist() + mfcc.std(axis=1).tolist()
        + [float(cent.mean()), float(cent.std())]
        + [float(zcr.mean()), float(zcr.std())]
        + [float(rms.mean()), float(rms.std())]
    )

def build_landmarker():
    base = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=base,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.FaceLandmarker.create_from_options(opts)

def process_video(video_path, feature_csv):
    os.makedirs(os.path.dirname(feature_csv), exist_ok=True)
    if os.path.exists(feature_csv) and os.path.getsize(feature_csv) > 200:
        return 1, 1
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0, 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dt = 1000.0 / fps
    total = frames_with_face = 0
    ts = 0.0
    lm = build_landmarker()
    with open(feature_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(VIDEO_HEADER)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            total += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = lm.detect_for_video(img, int(ts))
            if result.face_landmarks:
                frames_with_face += 1
                pts = result.face_landmarks[0]
                mar = compute_mar(pts)
                xs = [pts[i].x for i in LIP_LANDMARK_INDICES]
                ys = [pts[i].y for i in LIP_LANDMARK_INDICES]
                writer.writerow([total, round(ts, 1), round(mar, 5)] + xs + ys)
            ts += dt
    cap.release()
    lm.close()
    return total, frames_with_face

def shannon_entropy(text):
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())

def extract_text_features(text):
    if not text or not text.strip():
        return [0.0] * len(TEXT_FEAT_NAMES)
    words = re.findall(r"[a-z]+", text.lower())
    wc = len(words)
    if wc == 0:
        return [0.0] * len(TEXT_FEAT_NAMES)
    uwr = len(set(words)) / wc
    awl = sum(len(w) for w in words) / wc
    sents = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    sc = max(len(sents), 1)
    aws = wc / sc
    tc = len(text.strip()) or 1
    ent = shannon_entropy(text.strip())
    pd_ = sum(1 for c in text if c in string.punctuation) / tc
    dr = sum(1 for c in text if c.isdigit()) / tc
    return [float(wc), round(uwr, 6), round(awl, 6), float(sc),
            round(aws, 6), round(ent, 6), round(pd_, 6), round(dr, 6)]

def main():
    if not os.path.exists(MANIFEST_PATH):
        print(f"ERROR: {MANIFEST_PATH} not found.")
        return

    with open(MANIFEST_PATH, newline="", encoding="utf-8") as f:
        clips = list(csv.DictReader(f))

    print(f"Loaded {len(clips)} transcoded clips to extract.\n")
    os.makedirs(WORK_DIR, exist_ok=True)

    print("Loading Whisper 'base' model...")
    whisper_model = whisper.load_model(WHISPER_MODEL)
    print("Whisper ready.\n")

    aud_cols = [f"aud_{name}" for name in audio_feature_names()]
    vid_cols = [f"vid_{name}" for name in FEATURE_NAMES]
    txt_cols = [f"txt_{name}" for name in TEXT_FEAT_NAMES]

    out_fieldnames = ["clip_id"] + aud_cols + vid_cols + txt_cols + ["label", "corpus", "source"]

    extracted_rows = []

    for idx, item in enumerate(clips, 1):
        cid = item["clip_id"]
        vpath = item["transcoded_path"]
        lbl = item["label"]
        corpus = item["corpus"]
        src = item["source"]

        # 1. Audio
        wav_path = os.path.join(WORK_DIR, f"{cid}.wav")
        ok = extract_wav(vpath, wav_path)
        if not ok:
            print(f"  [{idx:03d}/{len(clips)}] Audio extraction failed: {cid}")
            aud_feats = [0.0] * len(aud_cols)
        else:
            aud_feats = extract_audio_features(wav_path)
            if aud_feats is None:
                aud_feats = [0.0] * len(aud_cols)

        # 2. Video
        vid_csv = os.path.join(WORK_DIR, f"{cid}_vid.csv")
        process_video(vpath, vid_csv)
        vid_feats = build_feature_vector(vid_csv)
        if vid_feats is None:
            vid_feats = [0.0] * len(FEATURE_NAMES)

        # 3. Text
        txt_file = os.path.join(WORK_DIR, f"{cid}_txt.txt")
        if not os.path.exists(txt_file):
            try:
                audio_arr = librosa.load(wav_path, sr=SR, mono=True)[0].astype(np.float32)
                res = whisper_model.transcribe(audio_arr, language="en", fp16=False)
                t_text = res["text"].strip()
                with open(txt_file, "w", encoding="utf-8") as tf:
                    tf.write(t_text)
            except Exception:
                t_text = ""
        else:
            with open(txt_file, encoding="utf-8") as tf:
                t_text = tf.read().strip()
        txt_feats = extract_text_features(t_text)

        row_dict = {"clip_id": cid, "label": lbl, "corpus": corpus, "source": src}
        for c, v in zip(aud_cols, aud_feats):
            row_dict[c] = round(v, 6)
        for c, v in zip(vid_cols, vid_feats):
            row_dict[c] = round(v, 6)
        for c, v in zip(txt_cols, txt_feats):
            row_dict[c] = round(v, 6)

        extracted_rows.append(row_dict)
        if idx % 20 == 0 or idx == len(clips):
            print(f"  [{idx:03d}/{len(clips)}] Features extracted: {cid[:40]}")

    with open(OUT_FEATURES_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_fieldnames)
        writer.writeheader()
        writer.writerows(extracted_rows)

    print("\n" + "=" * 70)
    print(f"SUCCESS: Extracted all {len(extracted_rows)} transcoded feature vectors.")
    print(f"Saved to: {OUT_FEATURES_CSV}")
    print("=" * 70)

if __name__ == "__main__":
    main()
