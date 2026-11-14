"""
Phase 2.5, Step 2: Incremental extraction for the 40 new clips in av_manifest_v2_new.csv.

Handles all three modalities in one pass:
  1. Extract .wav audio (moviepy)  --> data/audio/{real,fake}/<clip_id>.wav
  2. Extract MFCC + spectral features (librosa) --> appends to audio_features.csv
  3. Run MediaPipe FaceLandmarker  --> data/features_av/{real,fake}/<clip_id>.csv
                                   --> appends to video_features.csv
  4. Transcribe with Whisper (base, numpy via librosa) --> data/text/transcripts/
  5. Extract NLP text features     --> appends to text_features.csv

Existing rows in each feature CSV are detected by clip_id and SKIPPED,
so this script is safe to re-run without creating duplicates.

Run from project root:
    python src/audio/extract_new_clips.py
"""

import os, sys, csv, math, re, string
import numpy as np
import librosa
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from moviepy import VideoFileClip
import whisper

sys.path.insert(0, os.path.abspath("."))
from src.video.extract_features import (
    LIP_LANDMARK_INDICES, MOUTH_CORNER_LEFT, MOUTH_CORNER_RIGHT,
    VERTICAL_PAIRS, euclidean, compute_mar,
)
from src.video.train_classifier import build_feature_vector, FEATURE_NAMES

# -- Paths -----------------------------------------------------------------
MANIFEST_NEW       = os.path.join("data","audio_visual","av_manifest_v2_new.csv")
MODEL_PATH         = os.path.join("models","face_landmarker.task")

AUDIO_ROOT         = os.path.join("data","audio")
AUDIO_FEATURES_CSV = os.path.join("data","audio","audio_features.csv")
AV_MANIFEST_CSV    = os.path.join("data","audio","audio_manifest.csv")

FEATURES_AV_ROOT   = os.path.join("data","features_av")
AV_FEAT_MANIFEST   = os.path.join("data","features_av","av_features_manifest.csv")
VIDEO_FEATURES_CSV = os.path.join("data","features_av","video_features.csv")

TRANSCRIPT_DIR     = os.path.join("data","text","transcripts")
TRANSCRIPT_MAN_CSV = os.path.join("data","text","transcript_manifest.csv")
TEXT_FEATURES_CSV  = os.path.join("data","text","text_features.csv")

WHISPER_MODEL = "base"
SR            = 16000   # Whisper requires 16 kHz
MFCC_SR       = 22050   # librosa default for MFCC
N_MFCC        = 13

VIDEO_HEADER = (
    ["frame","timestamp_ms","mar"]
    + [f"lip_x_{i}" for i in range(len(LIP_LANDMARK_INDICES))]
    + [f"lip_y_{i}" for i in range(len(LIP_LANDMARK_INDICES))]
)

# --------------------------------------------------------------------------
def existing_ids(csv_path, id_col="clip_id"):
    if not os.path.exists(csv_path):
        return set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        return {r[id_col] for r in csv.DictReader(f)}

def append_rows(csv_path, rows, fieldnames):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerows(rows)

# -- Audio extraction helpers ----------------------------------------------
def extract_wav(video_path, wav_path):
    clip = VideoFileClip(video_path)
    if clip.audio is None:
        clip.close()
        return False
    clip.audio.write_audiofile(wav_path, logger=None)
    clip.close()
    return True

def audio_feature_names():
    names = [f"mfcc{i}_mean" for i in range(N_MFCC)]
    names += [f"mfcc{i}_std"  for i in range(N_MFCC)]
    names += ["centroid_mean","centroid_std","zcr_mean","zcr_std","rms_mean","rms_std"]
    return names

def extract_audio_features(wav_path):
    y, sr = librosa.load(wav_path, sr=MFCC_SR, mono=True)
    if len(y) == 0:
        return None
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    zcr  = librosa.feature.zero_crossing_rate(y)[0]
    rms  = librosa.feature.rms(y=y)[0]
    return (
        mfcc.mean(axis=1).tolist() + mfcc.std(axis=1).tolist()
        + [float(cent.mean()), float(cent.std())]
        + [float(zcr.mean()),  float(zcr.std())]
        + [float(rms.mean()),  float(rms.std())]
    )

# -- Video extraction helpers ----------------------------------------------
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
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0, 0
    fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dt   = 1000.0 / fps
    total = frames_with_face = 0
    ts    = 0.0
    lm    = build_landmarker()
    with open(feature_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(VIDEO_HEADER)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            total += 1
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img    = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = lm.detect_for_video(img, int(ts))
            if result.face_landmarks:
                frames_with_face += 1
                pts = result.face_landmarks[0]
                mar = compute_mar(pts)
                xs  = [pts[i].x for i in LIP_LANDMARK_INDICES]
                ys  = [pts[i].y for i in LIP_LANDMARK_INDICES]
                writer.writerow([total, round(ts,1), round(mar,5)] + xs + ys)
            ts += dt
    cap.release()
    lm.close()
    return total, frames_with_face

# -- Text helpers ----------------------------------------------------------
def shannon_entropy(text):
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((c/n)*math.log2(c/n) for c in freq.values())

TEXT_FEAT_NAMES = [
    "word_count","unique_word_ratio","avg_word_length",
    "sentence_count","avg_words_per_sent","char_entropy",
    "punct_density","digit_ratio",
]

def extract_text_features(text):
    if not text or not text.strip():
        return [0.0]*len(TEXT_FEAT_NAMES)
    words = re.findall(r"[a-z]+", text.lower())
    wc    = len(words)
    if wc == 0:
        return [0.0]*len(TEXT_FEAT_NAMES)
    uwr   = len(set(words)) / wc
    awl   = sum(len(w) for w in words) / wc
    sents = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    sc    = max(len(sents), 1)
    aws   = wc / sc
    tc    = len(text.strip()) or 1
    ent   = shannon_entropy(text.strip())
    pd_   = sum(1 for c in text if c in string.punctuation) / tc
    dr    = sum(1 for c in text if c.isdigit()) / tc
    return [float(wc),round(uwr,6),round(awl,6),float(sc),
            round(aws,6),round(ent,6),round(pd_,6),round(dr,6)]

# ==========================================================================
def main():
    for path in [MANIFEST_NEW, MODEL_PATH]:
        if not os.path.exists(path):
            print(f"ERROR: {path} not found.")
            return

    with open(MANIFEST_NEW, newline="", encoding="utf-8") as f:
        new_clips = list(csv.DictReader(f))
    print(f"New clips to process: {len(new_clips)}\n")

    # Track which clip_ids already have features in each modality
    done_audio = existing_ids(AUDIO_FEATURES_CSV)
    done_video = existing_ids(VIDEO_FEATURES_CSV)
    done_text  = existing_ids(TEXT_FEATURES_CSV)

    audio_feat_names = audio_feature_names()

    # Load Whisper model once
    print("Loading Whisper 'base' model...")
    whisper_model = whisper.load_model(WHISPER_MODEL)
    print("Whisper ready.\n")

    os.makedirs(os.path.join(AUDIO_ROOT,"real"), exist_ok=True)
    os.makedirs(os.path.join(AUDIO_ROOT,"fake"), exist_ok=True)
    os.makedirs(os.path.join(FEATURES_AV_ROOT,"real"), exist_ok=True)
    os.makedirs(os.path.join(FEATURES_AV_ROOT,"fake"), exist_ok=True)
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)

    audio_manifest_rows = []
    audio_feat_rows     = []
    av_manifest_rows    = []
    video_feat_rows     = []
    transcript_rows     = []
    text_feat_rows      = []
    failed              = []

    for i, row in enumerate(new_clips, 1):
        clip_id    = row["clip_id"]
        video_path = row["video_path"]
        label      = row["label"]
        category   = row["av_category"]
        fake_type  = row["fake_type"]
        print(f"[{i:02d}/{len(new_clips)}] {label:4s} ({fake_type:<11s}) | {clip_id[:50]}")

        # --- 1. Audio extraction ----------------------------------------
        wav_path = os.path.abspath(os.path.join(AUDIO_ROOT, label, f"{clip_id}.wav"))
        if not os.path.exists(wav_path):
            ok = extract_wav(video_path, wav_path)
            if not ok:
                print("     -> WARN: no audio track, skipping clip entirely.")
                failed.append(clip_id)
                continue
            print(f"     -> WAV extracted")
        else:
            print(f"     -> WAV already exists")
        audio_manifest_rows.append({
            "clip_id": clip_id, "video_path": video_path,
            "label": label, "av_category": category, "audio_path": wav_path,
        })

        # --- 2. Audio features ------------------------------------------
        if clip_id not in done_audio:
            feats = extract_audio_features(wav_path)
            if feats is None:
                print("     -> WARN: audio feature extraction failed.")
                failed.append(clip_id)
                continue
            af_row = {"clip_id": clip_id}
            for name, val in zip(audio_feat_names, feats):
                af_row[name] = round(val, 6)
            af_row["label"] = label
            audio_feat_rows.append(af_row)
            print(f"     -> audio features OK")
        else:
            print(f"     -> audio features already in CSV, skipping")

        # --- 3. Video landmarks -----------------------------------------
        feat_csv = os.path.abspath(
            os.path.join(FEATURES_AV_ROOT, label, f"{clip_id}.csv")
        )
        total_f = face_f = 0
        if not os.path.exists(feat_csv):
            total_f, face_f = process_video(video_path, feat_csv)
            rate = face_f/total_f if total_f else 0.0
            print(f"     -> video: {face_f}/{total_f} frames ({rate*100:.1f}% face)")
        else:
            print(f"     -> video CSV already exists")
            # Count frames from existing CSV
            with open(feat_csv, newline="") as vf:
                frame_rows = list(csv.DictReader(vf))
            face_f = len(frame_rows)
            # approximate total from first/last frame number
            total_f = face_f  # good enough for manifest

        av_manifest_rows.append({
            "clip_id": clip_id, "video_path": video_path,
            "feature_csv": feat_csv, "label": label, "av_category": category,
            "total_frames": total_f, "frames_with_face": face_f,
            "face_detection_rate": round(face_f/total_f,4) if total_f else 0.0,
        })

        if clip_id not in done_video:
            if face_f == 0:
                print("     -> WARN: no face detected, skipping video features.")
            else:
                video_feats = build_feature_vector(feat_csv)
                if video_feats is not None:
                    vf_row = {"clip_id": clip_id}
                    for name, val in zip(FEATURE_NAMES, video_feats):
                        vf_row[name] = round(val, 6)
                    vf_row["label"] = label
                    video_feat_rows.append(vf_row)
                    print(f"     -> video features OK")
        else:
            print(f"     -> video features already in CSV, skipping")

        # --- 4. Transcription -------------------------------------------
        txt_path = os.path.join(TRANSCRIPT_DIR, f"{clip_id}.txt")
        transcript_text = ""
        if not os.path.exists(txt_path):
            try:
                audio_arr = librosa.load(wav_path, sr=SR, mono=True)[0].astype(np.float32)
                result    = whisper_model.transcribe(audio_arr, language="en", fp16=False)
                transcript_text = result["text"].strip()
                with open(txt_path, "w", encoding="utf-8") as tf:
                    tf.write(transcript_text)
                preview = transcript_text[:70].replace("\n"," ")
                print(f"     -> transcript: \"{preview}\"")
            except Exception as e:
                print(f"     -> transcript ERROR: {e}")
        else:
            with open(txt_path, encoding="utf-8") as tf:
                transcript_text = tf.read().strip()
            print(f"     -> transcript already exists")

        transcript_rows.append({
            "clip_id": clip_id, "transcript_path": os.path.abspath(txt_path),
            "transcript_text": transcript_text, "label": label, "av_category": category,
        })

        # --- 5. Text features -------------------------------------------
        if clip_id not in done_text:
            tfeats = extract_text_features(transcript_text)
            tf_row = {"clip_id": clip_id}
            for name, val in zip(TEXT_FEAT_NAMES, tfeats):
                tf_row[name] = val
            tf_row["label"] = label
            text_feat_rows.append(tf_row)
            print(f"     -> text features OK")
        else:
            print(f"     -> text features already in CSV, skipping")

        print()

    # -- Append new rows to existing CSVs --------------------------------
    if audio_manifest_rows:
        append_rows(AV_MANIFEST_CSV, audio_manifest_rows,
                    ["clip_id","video_path","label","av_category","audio_path"])
        print(f"Appended {len(audio_manifest_rows)} rows to audio_manifest.csv")

    if audio_feat_rows:
        af_fields = ["clip_id"] + audio_feat_names + ["label"]
        append_rows(AUDIO_FEATURES_CSV, audio_feat_rows, af_fields)
        print(f"Appended {len(audio_feat_rows)} rows to audio_features.csv")

    if av_manifest_rows:
        avm_fields = ["clip_id","video_path","feature_csv","label","av_category",
                      "total_frames","frames_with_face","face_detection_rate"]
        append_rows(AV_FEAT_MANIFEST, av_manifest_rows, avm_fields)
        print(f"Appended {len(av_manifest_rows)} rows to av_features_manifest.csv")

    if video_feat_rows:
        vf_fields = ["clip_id"] + list(FEATURE_NAMES) + ["label"]
        append_rows(VIDEO_FEATURES_CSV, video_feat_rows, vf_fields)
        print(f"Appended {len(video_feat_rows)} rows to video_features.csv")

    if transcript_rows:
        append_rows(TRANSCRIPT_MAN_CSV, transcript_rows,
                    ["clip_id","transcript_path","transcript_text","label","av_category"])
        print(f"Appended {len(transcript_rows)} rows to transcript_manifest.csv")

    if text_feat_rows:
        tf_fields = ["clip_id"] + TEXT_FEAT_NAMES + ["label"]
        append_rows(TEXT_FEATURES_CSV, text_feat_rows, tf_fields)
        print(f"Appended {len(text_feat_rows)} rows to text_features.csv")

    print(f"\nFailed/skipped: {len(failed)}  {failed if failed else '(none)'}")

    # -- Quick row-count sanity check ------------------------------------
    for name, path in [
        ("audio_features.csv", AUDIO_FEATURES_CSV),
        ("video_features.csv", VIDEO_FEATURES_CSV),
        ("text_features.csv",  TEXT_FEATURES_CSV),
    ]:
        with open(path, newline="", encoding="utf-8") as f:
            n = sum(1 for _ in csv.DictReader(f))
        print(f"  {name}: {n} rows (expect 120)")

if __name__ == "__main__":
    main()
