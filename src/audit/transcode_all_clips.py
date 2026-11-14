"""
Step 2, Part A: Transcode ALL clips across all three corpora through one identical pipeline.

Standardized format:
  - Video: 256x256 resolution (-vf "scale=256:256,fps=25")
  - Video FPS: 25.0 fps constant frame rate
  - Video Codec: H.264 (libx264, yuv420p, crf=23, preset=fast)
  - Audio Sample Rate: 16,000 Hz (-ar 16000)
  - Audio Channels: Mono (-ac 1)
  - Audio Loudness Normalization: EBU R128 (-af "loudnorm=I=-16:TP=-1.5:LRA=11")
  - Audio Codec: AAC (-c:a aac -b:a 128k)

Outputs:
  - data/transcoded/FakeAVCeleb/{real,fake}/<clip_id>.mp4
  - data/transcoded/modern/{real,fake}/<clip_id>.mp4
  - data/transcoded/transcoded_manifest.csv
"""

import os
import sys
import subprocess
import pandas as pd
import imageio_ffmpeg
from concurrent.futures import ProcessPoolExecutor, as_completed

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
ORIG_MANIFEST = os.path.join("data", "audio_visual", "av_manifest_v2.csv")
MODERN_MANIFEST = os.path.join("data", "modern", "modern_manifest.csv")
TRANSCODED_DIR = os.path.join("data", "transcoded")
OUT_MANIFEST = os.path.join("data", "transcoded", "transcoded_manifest.csv")

def fix_path(p):
    if not os.path.exists(p):
        p_alt = p.replace("C:\\Users\\Admin\\deepfake-detector", "C:\\deepfake-detector").replace("C:/Users/Admin/deepfake-detector", "C:/deepfake-detector")
        if os.path.exists(p_alt):
            return p_alt
    return p

def transcode_clip(task):
    cid, in_path, out_path, label, corpus, source = task
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
        return {"clip_id": cid, "transcoded_path": os.path.abspath(out_path), "label": label, "corpus": corpus, "source": source, "status": "cached"}

    cmd = [
        FFMPEG_EXE, "-y",
        "-i", in_path,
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
        out_path
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode == 0:
        return {"clip_id": cid, "transcoded_path": os.path.abspath(out_path), "label": label, "corpus": corpus, "source": source, "status": "ok"}
    else:
        # Fallback if loudnorm fails on short silent clips
        cmd_fallback = [
            FFMPEG_EXE, "-y",
            "-i", in_path,
            "-vf", "scale=256:256,fps=25",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "23",
            "-preset", "fast",
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "aac",
            "-b:a", "128k",
            out_path
        ]
        res2 = subprocess.run(cmd_fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res2.returncode == 0:
            return {"clip_id": cid, "transcoded_path": os.path.abspath(out_path), "label": label, "corpus": corpus, "source": source, "status": "ok_fallback"}
        return {"clip_id": cid, "transcoded_path": None, "label": label, "corpus": corpus, "source": source, "status": f"err: {res2.stderr.decode('utf-8', errors='ignore')[:100]}"}

def main():
    os.makedirs(TRANSCODED_DIR, exist_ok=True)
    df_orig = pd.read_csv(ORIG_MANIFEST)
    df_mod = pd.read_csv(MODERN_MANIFEST)

    tasks = []
    # 1. FakeAVCeleb
    for _, row in df_orig.iterrows():
        cid = row["clip_id"]
        vpath = fix_path(row["video_path"])
        lbl = row["label"]
        out_p = os.path.join(TRANSCODED_DIR, "FakeAVCeleb", lbl, f"{cid}.mp4")
        tasks.append((cid, vpath, out_p, lbl, "FakeAVCeleb", row.get("fake_type", lbl)))

    # 2. Modern
    for _, row in df_mod.iterrows():
        cid = row["clip_id"]
        vpath = fix_path(row["video_path"])
        lbl = row["label"]
        corpus = "CelebV-HQ" if lbl == "real" else "TalkingHeadBench"
        out_p = os.path.join(TRANSCODED_DIR, "modern", lbl, f"{cid}.mp4")
        tasks.append((cid, vpath, out_p, lbl, corpus, row["source"]))

    print(f"Total clips to transcode through standardized pipeline: {len(tasks)}")

    results = []
    # Process sequentially or with modest concurrency
    for i, t in enumerate(tasks, 1):
        res = transcode_clip(t)
        results.append(res)
        if i % 25 == 0 or i == len(tasks):
            print(f"  [{i:03d}/{len(tasks)}] Transcoded ({res['status']}): {res['clip_id'][:40]}")

    df_out = pd.DataFrame(results)
    df_out.to_csv(OUT_MANIFEST, index=False)
    print("\n" + "=" * 70)
    print(f"Transcoding complete. Results saved to: {OUT_MANIFEST}")
    print(f"Total successful: {sum(df_out['status'].isin(['ok', 'ok_fallback', 'cached']))}/{len(df_out)}")
    print("=" * 70)

if __name__ == "__main__":
    main()
