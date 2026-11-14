"""
Step 6: Extract numeric lip-movement features from a video and save to CSV.

For each frame, computes the Mouth Aspect Ratio (MAR) - a single number
representing how open the mouth is, calculated from lip landmark
distances. This is the same idea used in blink-detection (Eye Aspect
Ratio) research, applied to the mouth.

MAR = average(vertical lip distances) / horizontal lip distance
A higher MAR means a more open mouth.

Also saves the raw (x, y) coordinates of the tracked lip points per
frame, so we have richer data available if MAR alone isn't enough
once we get to modeling.

Usage:
    python src/video/extract_features.py <video_path> <output_csv_path>

Example:
    python src/video/extract_features.py data/original_sequences/youtube/c23/videos/183.mp4 data/features/183_real.csv
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import os
import sys
import csv
import math

MODEL_PATH = "models/face_landmarker.task"

# Same 39-point lip contour used in the landmark_test.py visualization
LIP_LANDMARK_INDICES = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    146, 91, 181, 84, 17, 314, 405, 321, 375,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    95, 88, 178, 87, 14, 317, 402, 318, 324,
]

# Landmark index pairs used to compute Mouth Aspect Ratio (MAR)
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


def main():
    if len(sys.argv) != 3:
        print("Usage: python src/video/extract_features.py <video_path> <output_csv_path>")
        return

    video_path = sys.argv[1]
    output_csv = sys.argv[2]

    if not os.path.exists(video_path):
        print(f"ERROR: Video not found at {video_path}")
        return
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found at {MODEL_PATH}")
        return

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("ERROR: Could not open video file.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_duration_ms = 1000.0 / fps
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Processing: {video_path}")
    print(f"  FPS: {fps:.1f}, Frames: {total_frames}")

    # CSV header: frame, timestamp_ms, mar, then lip_x_0..38, lip_y_0..38
    header = ["frame", "timestamp_ms", "mar"]
    header += [f"lip_x_{i}" for i in range(len(LIP_LANDMARK_INDICES))]
    header += [f"lip_y_{i}" for i in range(len(LIP_LANDMARK_INDICES))]

    rows_written = 0
    frames_with_face = 0
    frame_count = 0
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
                rows_written += 1
            # If no face detected in a frame, we simply skip that row
            # (keeps the CSV clean; we track dropped frames via the printed stats)

            timestamp_ms += frame_duration_ms

    cap.release()
    landmarker.close()

    print(f"Done. Face detected in {frames_with_face}/{frame_count} frames "
          f"({100 * frames_with_face / max(frame_count,1):.1f}%)")
    print(f"Saved {rows_written} rows to: {output_csv}")


if __name__ == "__main__":
    main()
