"""
Phase 2, Step 1: Batch lip-landmark extraction on the 80 FakeAVCeleb clips.

Reads:  data/audio_visual/av_manifest.csv  (the shared 80-clip manifest)
Writes: data/features_av/real/<clip_id>.csv
        data/features_av/fake/<clip_id>.csv
        data/features_av/av_features_manifest.csv
          columns: clip_id, video_path, feature_csv, label, av_category,
                   total_frames, frames_with_face, face_detection_rate

The per-clip CSV format is identical to what src/video/extract_features.py
produces (frame, timestamp_ms, mar, lip_x_0..38, lip_y_0..38), so
train_video_av_classifier.py can reuse train_classifier.py's feature builder.

Run from project root:
    python src/video/extract_features_av.py
"""

import os
import sys
import csv
import math

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# -- Import shared constants from the existing extractor --------------------
# (avoids duplicating the landmark index list and MAR formula)
sys.path.insert(0, os.path.abspath("."))
from src.video.extract_features import (
    LIP_LANDMARK_INDICES,
    MOUTH_CORNER_LEFT,
    MOUTH_CORNER_RIGHT,
    VERTICAL_PAIRS,
    euclidean,
    compute_mar,
)

MODEL_PATH       = os.path.join("models", "face_landmarker.task")
AV_MANIFEST_IN   = os.path.join("data", "audio_visual", "av_manifest.csv")
FEATURES_AV_ROOT = os.path.join("data", "features_av")
MANIFEST_OUT     = os.path.join(FEATURES_AV_ROOT, "av_features_manifest.csv")

# CSV header -- same layout as extract_features.py
HEADER = (
    ["frame", "timestamp_ms", "mar"]
    + [f"lip_x_{i}" for i in range(len(LIP_LANDMARK_INDICES))]
    + [f"lip_y_{i}" for i in range(len(LIP_LANDMARK_INDICES))]
)


def process_clip(video_path, output_csv, landmarker):
    """
    Run the FaceLandmarker on every frame of video_path.
    Write one CSV row per frame where a face was detected.
    Returns (total_frames, frames_with_face).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0, 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_duration_ms = 1000.0 / fps

    frame_count      = 0
    frames_with_face = 0
    timestamp_ms     = 0.0

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, int(timestamp_ms))

            if result.face_landmarks:
                frames_with_face += 1
                lm  = result.face_landmarks[0]
                mar = compute_mar(lm)
                xs  = [lm[i].x for i in LIP_LANDMARK_INDICES]
                ys  = [lm[i].y for i in LIP_LANDMARK_INDICES]
                writer.writerow(
                    [frame_count, round(timestamp_ms, 1), round(mar, 5)] + xs + ys
                )

            timestamp_ms += frame_duration_ms

    cap.release()
    return frame_count, frames_with_face


def build_landmarker():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"MediaPipe model not found: {MODEL_PATH}")
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.FaceLandmarker.create_from_options(options)


def main():
    if not os.path.exists(AV_MANIFEST_IN):
        print(f"ERROR: {AV_MANIFEST_IN} not found. Run build_av_manifest.py first.")
        return

    with open(AV_MANIFEST_IN, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Processing {len(rows)} clips with MediaPipe FaceLandmarker...\n")

    os.makedirs(os.path.join(FEATURES_AV_ROOT, "real"), exist_ok=True)
    os.makedirs(os.path.join(FEATURES_AV_ROOT, "fake"), exist_ok=True)

    # One landmarker instance reused across all clips (VIDEO mode requires
    # monotonically increasing timestamps, so we recreate it per clip)
    out_rows = []
    total_frames_all  = 0
    face_frames_all   = 0
    no_face_clips     = []

    for i, row in enumerate(rows, 1):
        clip_id    = row["clip_id"]
        video_path = row["video_path"]
        label      = row["label"]
        category   = row["av_category"]

        feature_csv = os.path.abspath(
            os.path.join(FEATURES_AV_ROOT, label, f"{clip_id}.csv")
        )

        print(f"[{i:02d}/{len(rows)}] {label:4s} | {clip_id[:55]}")

        # Recreate landmarker per clip -- VIDEO mode timestamp must reset
        landmarker = build_landmarker()
        try:
            total_f, face_f = process_clip(video_path, feature_csv, landmarker)
        finally:
            landmarker.close()

        if total_f == 0:
            print("     -> WARNING: could not open video, skipping.")
            no_face_clips.append(clip_id)
            continue

        rate = face_f / total_f if total_f else 0.0
        print(f"     -> {face_f}/{total_f} frames with face  ({rate*100:.1f}%)")

        total_frames_all += total_f
        face_frames_all  += face_f

        if face_f == 0:
            no_face_clips.append(clip_id)

        out_rows.append({
            "clip_id":            clip_id,
            "video_path":         video_path,
            "feature_csv":        feature_csv,
            "label":              label,
            "av_category":        category,
            "total_frames":       total_f,
            "frames_with_face":   face_f,
            "face_detection_rate": round(rate, 4),
        })

    # Write features manifest
    fieldnames = [
        "clip_id", "video_path", "feature_csv", "label", "av_category",
        "total_frames", "frames_with_face", "face_detection_rate",
    ]
    with open(MANIFEST_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    # ── Summary ─────────────────────────────────────────────────────────────
    overall_rate = face_frames_all / total_frames_all if total_frames_all else 0.0
    print(f"\n{'='*55}")
    print(f"VIDEO EXTRACTION SUMMARY (FakeAVCeleb subset)")
    print(f"{'='*55}")
    print(f"  Clips processed       : {len(out_rows)}/{len(rows)}")
    print(f"  Total frames          : {total_frames_all}")
    print(f"  Frames with face      : {face_frames_all}")
    print(f"  Overall detection rate: {overall_rate*100:.1f}%")
    if no_face_clips:
        print(f"  Zero-face clips ({len(no_face_clips)}): {no_face_clips}")
    print(f"  Manifest saved to     : {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
