"""
Phase 7, Item 1: Single source of truth for video preprocessing.

Provides normalize_video(in_path, out_path) using identical standardized parameters:
  - Video: 256x256 resolution, constant 25.0 FPS, H.264 (yuv420p, CRF 23, preset fast)
  - Audio: 16,000 Hz, Mono, AAC 128k, EBU R128 loudnorm (I=-16, TP=-1.5, LRA=11)
  - Uses imageio_ffmpeg bundled binary (no OS PATH dependency)
"""

import os
import sys
import subprocess
from pathlib import Path
from src.config import get_ffmpeg_binary

def normalize_video(in_path: str, out_path: str) -> str:
    """
    Standardize an input video to the exact specifications used during model training:
      - 256x256, 25.0 fps CFR, H.264
      - 16 kHz mono audio with EBU R128 loudnorm
    
    Returns the path to the normalized video file.
    Raises RuntimeError on failure.
    """
    in_path_str = str(Path(in_path).resolve())
    out_path_str = str(Path(out_path).resolve())

    if not os.path.exists(in_path_str):
        raise FileNotFoundError(f"Input video file not found: {in_path_str}")

    os.makedirs(os.path.dirname(out_path_str), exist_ok=True)
    ffmpeg_exe = get_ffmpeg_binary()

    # Primary normalization command with loudnorm
    cmd = [
        ffmpeg_exe, "-y",
        "-i", in_path_str,
        "-vf", "scale=256:256,fps=25",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "23",
        "-preset", "fast",
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "aac",
        "-b:a", "128k",
        out_path_str
    ]

    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode == 0 and os.path.exists(out_path_str) and os.path.getsize(out_path_str) > 500:
        return out_path_str

    # Fallback without loudnorm (handles videos with silent audio or very short tracks)
    cmd_fallback = [
        ffmpeg_exe, "-y",
        "-i", in_path_str,
        "-vf", "scale=256:256,fps=25",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "23",
        "-preset", "fast",
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "aac",
        "-b:a", "128k",
        out_path_str
    ]
    res2 = subprocess.run(cmd_fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res2.returncode == 0 and os.path.exists(out_path_str) and os.path.getsize(out_path_str) > 500:
        return out_path_str

    # Video-only fallback if video has no audio track at all
    cmd_video_only = [
        ffmpeg_exe, "-y",
        "-i", in_path_str,
        "-vf", "scale=256:256,fps=25",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "23",
        "-preset", "fast",
        "-an",
        out_path_str
    ]
    res3 = subprocess.run(cmd_video_only, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res3.returncode == 0 and os.path.exists(out_path_str) and os.path.getsize(out_path_str) > 500:
        return out_path_str

    err_msg = res2.stderr.decode("utf-8", errors="ignore")
    raise RuntimeError(f"FFmpeg normalization failed for {in_path_str}: {err_msg[:300]}")
