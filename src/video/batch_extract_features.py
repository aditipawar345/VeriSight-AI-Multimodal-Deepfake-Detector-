"""
Step 6c: Batch-extract lip landmark features from every downloaded video.

Walks through data/original_sequences (real) and data/manipulated_sequences
(fake, one subfolder per manipulation type), runs the same MAR + lip
landmark extraction as extract_features.py on each video, and saves:

  1. One feature CSV per video, under data/features/<label>/<name>.csv
  2. A single manifest CSV (data/features/manifest.csv) listing every
     video processed, its label (real/fake), manipulation type, and
     the path to its feature CSV - this manifest is what we'll load
     later when training the classifier.

Run from the project root:
    python src/video/batch_extract_features.py
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import os
import csv
import math
import glob

MODEL_PATH = "models/face_landmarker.task"
DATA_ROOT = "data"
FEATURES_ROOT = "data/features"
MANIFEST_PATH = "data/features/manifest.csv"

LIP_LANDMARK_INDICES = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    146, 91, 181, 84, 17, 314, 405, 321, 375,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    95, 88, 178, 87, 14, 317, 402, 318, 324,
]
MOUTH_CORNER_LEFT = 61
MOUTH_CORNER_RIGHT = 291
VERTICAL_PAIRS = [(13, 14), (81, 178), (311, 402)]


def euclidean(p1, p2):
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


def compute_mar(landmarks):
    horizontal = euclidean(landmarks[MOUTH_CORNER_LEFT], landmarks[MOUTH_CORNER_RIGHT])
    if horizontal == 0:
        return 0.0
    vertical_sum = sum(euclidean(landmarks[a], landmarks[b]) for a, b in VERTICAL_PAIRS)
    return vertical_sum / (3 * horizontal)


def find_videos():
    """Returns a list of (video_path, label, manipulation_type)."""
    videos = []

    # Real videos
    real_videos = glob.glob(os.path.join(DATA_ROOT, "original_sequences", "youtube", "c23", "videos", "*.mp4"))
    for v in real_videos:
        videos.append((v, "real", "original"))

    # Fake videos - one folder per manipulation type
    manip_root = os.path.join(DATA_ROOT, "manipulated_sequences")
    if os.path.isdir(manip_root):
        for manip_type in sorted(os.listdir(manip_root)):
            fake_videos = glob.glob(os.path.join(manip_root, manip_type, "c23", "videos", "*.mp4"))
            for v in fake_videos:
                videos.append((v, "fake", manip_type))

    return videos


def extract_one_video(video_path, landmarker, output_csv):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0, 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_duration_ms = 1000.0 / fps

    header = ["frame", "timestamp_ms", "mar"]
    header += [f"lip_x_{i}" for i in range(len(LIP_LANDMARK_INDICES))]
    header += [f"lip_y_{i}" for i in range(len(LIP_LANDMARK_INDICES))]

    frame_count = 0
    frames_with_face = 0
    timestamp_ms = 0

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = landmarker.detect_for_video(mp_image, int(timestamp_ms))

            if result.face_landmarks:
                frames_with_face += 1
                landmarks = result.face_landmarks[0]
                mar = compute_mar(landmarks)
                xs = [landmarks[i].x for i in LIP_LANDMARK_INDICES]
                ys = [landmarks[i].y for i in LIP_LANDMARK_INDICES]
                writer.writerow([frame_count, round(timestamp_ms, 1), round(mar, 5)] + xs + ys)

            timestamp_ms += frame_duration_ms

    cap.release()
    return frame_count, frames_with_face


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found at {MODEL_PATH}")
        return

    videos = find_videos()
    if not videos:
        print("ERROR: No videos found under data/original_sequences or data/manipulated_sequences.")
        return

    print(f"Found {len(videos)} videos to process.\n")

    os.makedirs(FEATURES_ROOT, exist_ok=True)
    os.makedirs(os.path.join(FEATURES_ROOT, "real"), exist_ok=True)
    os.makedirs(os.path.join(FEATURES_ROOT, "fake"), exist_ok=True)

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    manifest_rows = []

    for i, (video_path, label, manip_type) in enumerate(videos, start=1):
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_csv = os.path.join(FEATURES_ROOT, label, f"{manip_type}_{video_name}.csv")

        print(f"[{i}/{len(videos)}] {label:5s} | {manip_type:15s} | {os.path.basename(video_path)}")

        # Fresh landmarker instance per video avoids timestamp-ordering issues
        landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        total_frames, frames_with_face = extract_one_video(video_path, landmarker, output_csv)
        landmarker.close()

        detection_rate = 100 * frames_with_face / max(total_frames, 1)
        print(f"    -> {frames_with_face}/{total_frames} frames ({detection_rate:.1f}%) saved to {output_csv}")

        manifest_rows.append({
            "video_path": video_path,
            "feature_csv": output_csv,
            "label": label,
            "manipulation_type": manip_type,
            "total_frames": total_frames,
            "frames_with_face": frames_with_face,
            "detection_rate_pct": round(detection_rate, 1),
        })

    with open(MANIFEST_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"\nAll done. Processed {len(videos)} videos.")
    print(f"Manifest saved to: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
