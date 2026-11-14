"""
Compute benchmark with fixed sampling procedure and seed:
- 20 clips selected with fixed seed = 42.
- Sampling procedure: for each clip with N frames, exactly 16 evenly spaced frames:
  indices = np.linspace(0, max(0, N - 1), 16, dtype=int).
- Landmarker processes exactly 16 frames per clip (320 frames total).
- Reports per-stage times:
  Stage 1: Landmark extraction & crop (MediaPipe)
  Stage 2: Visual forward pass (ResNet18: 16 frames mean+std)
  Stage 3: Audio forward pass (Wav2Vec2: 6.0s audio mean-pooled)
- Recomputes projections for Amendment 02 candidate pools.
"""

import time
import sys
import cv2
import torch
import torchvision.models as models
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def main():
    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("=" * 80)
    print(f"Execution Timing Benchmark on 20 Clips (Fixed Seed = {SEED})")
    print("=" * 80)

    # 1. Landmark extraction timing on 20 clips
    from src.config import FACE_LANDMARKER_PATH
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    base_options = mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_PATH))
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5
    )
    detector = mp_vision.FaceLandmarker.create_from_options(options)

    # Select 20 clips deterministically
    all_transcoded = sorted(list(Path("data/transcoded").rglob("*.mp4")))
    rng = np.random.RandomState(SEED)
    selected_idx = rng.choice(len(all_transcoded), size=20, replace=False)
    benchmark_clips = [all_transcoded[i] for i in sorted(selected_idx)]

    print(f"Selected 20 benchmark clips deterministically (Seed {SEED}).")
    print(f"Sampling procedure: 16 evenly spaced frames via np.linspace(0, N-1, 16, dtype=int).")

    clip_frames_processed = []
    t0 = time.time()
    for p in benchmark_clips:
        cap = cv2.VideoCapture(str(p))
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_indices = np.linspace(0, max(0, fc - 1), 16, dtype=int)
        frames_read = 0
        for fidx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ret, frame = cap.read()
            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                detector.detect(mp_img)
                frames_read += 1
        cap.release()
        clip_frames_processed.append(frames_read)

    t_landmarks = time.time() - t0
    total_frames = sum(clip_frames_processed)
    per_clip_landmarks = t_landmarks / len(benchmark_clips)
    per_frame_landmarks = t_landmarks / total_frames

    print(f"\nStage 1: Landmark Extraction (MediaPipe FaceLandmarker)")
    print(f"  Frames processed per clip: {clip_frames_processed[0]} (Total frames across 20 clips: {total_frames})")
    print(f"  Total Stage 1 time       : {t_landmarks:.3f}s")
    print(f"  Per-frame time           : {per_frame_landmarks * 1000:.2f} ms/frame")
    print(f"  Per-clip time            : {per_clip_landmarks:.3f} s/clip")

    # 2. ResNet18 forward pass timing (16 crops of 224x224)
    resnet = models.resnet18(weights=None)
    resnet.eval()
    dummy_visual = torch.randn(20, 16, 3, 224, 224)

    t0 = time.time()
    with torch.no_grad():
        for i in range(20):
            out = resnet(dummy_visual[i]) # (16, 1000)
            mean_feat = out.mean(dim=0)
            std_feat = out.std(dim=0)
    t_resnet = time.time() - t0
    per_clip_resnet = t_resnet / 20

    print(f"\nStage 2: Visual Representation (ResNet18, 16 crops mean + std)")
    print(f"  Total Stage 2 time       : {t_resnet:.3f}s")
    print(f"  Per-clip time            : {per_clip_resnet:.3f} s/clip")

    # 3. Wav2Vec2 forward pass timing (6.0s 16kHz audio = 96,000 samples)
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    w2v_config = Wav2Vec2Config()
    w2v = Wav2Vec2Model(w2v_config)
    w2v.eval()
    dummy_audio = torch.randn(1, 96000)

    t0 = time.time()
    with torch.no_grad():
        for i in range(20):
            out = w2v(dummy_audio).last_hidden_state # (1, T, 768)
            mean_aud = out.mean(dim=1)
    t_w2v = time.time() - t0
    per_clip_w2v = t_w2v / 20

    print(f"\nStage 3: Audio Representation (Wav2Vec2-base, 6.0s mean-pooled)")
    print(f"  Total Stage 3 time       : {t_w2v:.3f}s")
    print(f"  Per-clip time            : {per_clip_w2v:.3f} s/clip")

    total_per_clip = per_clip_landmarks + per_clip_resnet + per_clip_w2v
    print(f"\nTotal Pipeline Execution Time: {total_per_clip:.3f} s/clip")

    print("\n" + "=" * 80)
    print("Recomputed Runtime Projections for Amendment 02 Candidate Pools")
    print("=" * 80)
    pools = [
        ("Subsampled Balanced Pool (300 dev + 600 test = 900 clips)", 900),
        ("Amendment 02 DEV Pool (1,891 clips)", 1891),
        ("Amendment 02 TEST Pool (10,623 clips)", 10623),
        ("Full Combined Amendment 02 Pool (12,514 clips)", 12514),
    ]
    for name, n in pools:
        tot_s = n * total_per_clip
        print(f"  {name:<55}: {tot_s / 60:6.1f} min ({tot_s / 3600:4.2f} hours)")
    print("=" * 80)

if __name__ == "__main__":
    main()
