"""
Step 5: Face + lip landmark detection test (MediaPipe Tasks API, v1.0+).

Opens a video, runs face landmark detection on each frame using the
MediaPipe FaceLandmarker task, draws the lip landmarks on top, and
saves the result as a new video so we can visually confirm detection
works.

Requires the model file at models/face_landmarker.task
(download instructions given alongside this script).

Run from the project root:
    python src/video/landmark_test.py
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import os

# ---- CONFIG: change these paths as needed ----
VIDEO_PATH = "data/original_sequences/youtube/c23/videos/183.mp4"
OUTPUT_PATH = "data/landmark_test_output.mp4"
MODEL_PATH = "models/face_landmarker.task"
# ------------------------------------------------

# Standard MediaPipe Face Mesh lip landmark indices (outer + inner contour).
# These indices are fixed for every detection - same points every time.
LIP_LANDMARK_INDICES = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,   # upper lip outer
    146, 91, 181, 84, 17, 314, 405, 321, 375,          # lower lip outer
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,       # upper lip inner
    95, 88, 178, 87, 14, 317, 402, 318, 324,           # lower lip inner
]


def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"ERROR: Video not found at {VIDEO_PATH}")
        return
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found at {MODEL_PATH}")
        print("Download it first - see the instructions provided with this script.")
        return

    # --- Set up the FaceLandmarker in VIDEO mode ---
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

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("ERROR: Could not open video file.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_duration_ms = 1000.0 / fps

    print(f"Video loaded: {VIDEO_PATH}")
    print(f"  Resolution: {width}x{height}, FPS: {fps:.1f}, Frames: {total_frames}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

    frames_with_face = 0
    frame_count = 0
    timestamp_ms = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = landmarker.detect_for_video(mp_image, int(timestamp_ms))
        timestamp_ms += frame_duration_ms

        if result.face_landmarks:
            frames_with_face += 1
            landmarks = result.face_landmarks[0]  # first (only) face
            for idx in LIP_LANDMARK_INDICES:
                lm = landmarks[idx]
                x_px = int(lm.x * width)
                y_px = int(lm.y * height)
                cv2.circle(frame, (x_px, y_px), 2, (0, 255, 0), -1)

        out.write(frame)

        if frame_count % 20 == 0:
            print(f"  Processed {frame_count}/{total_frames} frames...")

    cap.release()
    out.release()
    landmarker.close()

    print("\nDone.")
    print(f"Face detected in {frames_with_face}/{frame_count} frames "
          f"({100 * frames_with_face / max(frame_count,1):.1f}%)")
    print(f"Output saved to: {OUTPUT_PATH}")
    print("Open that file to visually confirm the lip landmarks are tracking correctly.")


if __name__ == "__main__":
    main()
