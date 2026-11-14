"""
Step 1: Audit video and audio metadata across all groups:
  - FakeAVCeleb-real (60 clips)
  - FakeAVCeleb-fake (60 clips: audio_fake, video_fake, mixed)
  - CelebV-HQ-real (25 clips)
  - TalkingHeadBench-fake (25 clips)

Extracts:
  - Video: resolution (width x height), fps, duration, video codec, video bitrate
  - Audio: sample rate, channels, audio codec, audio bitrate
Flags any metadata feature that nearly or completely separates real from fake.
"""

import os
import sys
import subprocess
import json
import pandas as pd
import numpy as np
import imageio_ffmpeg
import cv2
import librosa

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
# FFprobe might be next to ffmpeg or we can use ffprobe / opencv + soundfile / librosa
ORIG_MANIFEST = os.path.join("data", "audio_visual", "av_manifest_v2.csv")
MODERN_MANIFEST = os.path.join("data", "modern", "modern_manifest.csv")
OUT_AUDIT_CSV = os.path.join("data", "audit", "metadata_audit.csv")

def get_clip_metadata(video_path):
    info = {
        "width": None, "height": None, "fps": None, "video_duration": None,
        "video_frames": None, "video_fourcc": None,
        "audio_sr": None, "audio_duration": None, "audio_channels": None
    }
    try:
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            info["fps"] = round(float(cap.get(cv2.CAP_PROP_FPS)), 2)
            info["video_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if info["fps"] > 0:
                info["video_duration"] = round(info["video_frames"] / info["fps"], 2)
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            info["video_fourcc"] = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
            cap.release()
    except Exception as e:
        pass

    try:
        import soundfile as sf
        # Extract audio info directly via soundfile if possible, or librosa/moviepy
        from moviepy import VideoFileClip
        clip = VideoFileClip(video_path)
        if clip.audio is not None:
            info["audio_sr"] = clip.audio.fps
            info["audio_duration"] = round(float(clip.audio.duration), 2)
            info["audio_channels"] = clip.audio.nchannels
        clip.close()
    except Exception as e:
        pass

    # File size
    if os.path.exists(video_path):
        info["filesize_kb"] = round(os.path.getsize(video_path) / 1024, 1)
        if info["video_duration"] and info["video_duration"] > 0:
            info["approx_total_bitrate_kbps"] = round((info["filesize_kb"] * 8) / info["video_duration"], 1)

    return info

def fix_path(p):
    if not os.path.exists(p):
        p_alt = p.replace("C:\\Users\\Admin\\deepfake-detector", "C:\\deepfake-detector").replace("C:/Users/Admin/deepfake-detector", "C:/deepfake-detector")
        if os.path.exists(p_alt):
            return p_alt
    return p

def main():
    os.makedirs(os.path.join("data", "audit"), exist_ok=True)
    df_orig = pd.read_csv(ORIG_MANIFEST)
    df_mod = pd.read_csv(MODERN_MANIFEST)

    records = []

    print("Auditing FakeAVCeleb clips (120)...")
    for _, row in df_orig.iterrows():
        cid = row["clip_id"]
        vpath = fix_path(row["video_path"])
        lbl = row["label"]
        grp = f"FakeAVCeleb_{lbl}"
        m = get_clip_metadata(vpath)
        m["clip_id"] = cid
        m["video_path"] = vpath
        m["label"] = lbl
        m["corpus"] = "FakeAVCeleb"
        m["group"] = grp
        m["source"] = row.get("fake_type", lbl)
        records.append(m)

    print("Auditing Modern clips (50)...")
    for _, row in df_mod.iterrows():
        cid = row["clip_id"]
        vpath = fix_path(row["video_path"])
        lbl = row["label"]
        corpus = "CelebV-HQ" if lbl == "real" else "TalkingHeadBench"
        grp = f"{corpus}_{lbl}"
        m = get_clip_metadata(vpath)
        m["clip_id"] = cid
        m["video_path"] = vpath
        m["label"] = lbl
        m["corpus"] = corpus
        m["group"] = grp
        m["source"] = row["source"]
        records.append(m)

    df_audit = pd.DataFrame(records)
    df_audit["res_str"] = df_audit["width"].astype(str) + "x" + df_audit["height"].astype(str)
    df_audit.to_csv(OUT_AUDIT_CSV, index=False)
    print(f"Metadata audit saved to: {OUT_AUDIT_CSV}\n")

    print("=" * 90)
    print("METADATA AUDIT SUMMARY BY GROUP")
    print("=" * 90)
    for grp, g_df in df_audit.groupby("group"):
        print(f"\nGroup: {grp} (n={len(g_df)})")
        print(f"  Resolution: {dict(g_df['res_str'].value_counts())}")
        print(f"  FPS: {dict(g_df['fps'].value_counts())}")
        print(f"  Duration: mean={g_df['video_duration'].mean():.2f}s, min={g_df['video_duration'].min():.2f}s, max={g_df['video_duration'].max():.2f}s")
        print(f"  Audio SR: {dict(g_df['audio_sr'].value_counts())}")
        print(f"  Bitrate (kbps): mean={g_df['approx_total_bitrate_kbps'].mean():.1f}, min={g_df['approx_total_bitrate_kbps'].min():.1f}, max={g_df['approx_total_bitrate_kbps'].max():.1f}")
        print(f"  Video FourCC: {dict(g_df['video_fourcc'].value_counts())}")

    print("\n" + "=" * 90)
    print("CONFOUND AUDIT: CROSS-TABULATIONS (Real vs Fake)")
    print("=" * 90)

    print("\n[1] RESOLUTION BY GROUP:")
    print(pd.crosstab(df_audit["group"], df_audit["res_str"]))

    print("\n[2] FPS BY GROUP:")
    print(pd.crosstab(df_audit["group"], df_audit["fps"]))

    print("\n[3] AUDIO SAMPLE RATE BY GROUP:")
    print(pd.crosstab(df_audit["group"], df_audit["audio_sr"]))

    print("\n[4] CODEC / FOURCC BY GROUP:")
    print(pd.crosstab(df_audit["group"], df_audit["video_fourcc"]))

    # Focus specifically on Modern Real vs Modern Fake
    df_mod_only = df_audit[df_audit["corpus"].isin(["CelebV-HQ", "TalkingHeadBench"])]
    print("\n" + "=" * 90)
    print("CRITICAL: CELEBV-HQ REAL VS TALKINGHEADBENCH FAKE")
    print("=" * 90)
    for col in ["res_str", "fps", "audio_sr", "video_fourcc"]:
        print(f"\nConfound Check: {col}")
        print(pd.crosstab(df_mod_only["label"], df_mod_only[col], margins=True))

if __name__ == "__main__":
    main()
