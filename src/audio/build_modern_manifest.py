"""
Phase 6, Step 1: Download a small, balanced modern deepfake subset.

Sources:
- Fake: luchaoqi/TalkingHeadBench (2025/2026 state-of-the-art deepfake avatars:
        LivePortrait, Hallo, Hallo2, AniPortraitAudio, EmoPortrait)
- Real: saeed-5959/celebv_hq_head_talking (High-resolution authentic talking-head clips with audio)

Samples 25 real and 25 fake modern clips, downloads them to data/modern/videos/real and data/modern/videos/fake,
and generates data/modern/modern_manifest.csv.
"""

import os
import sys
import csv
import random
import argparse
import shutil
from huggingface_hub import HfApi, hf_hub_download, get_token
from moviepy import VideoFileClip

REPO_FAKE = "luchaoqi/TalkingHeadBench"
REPO_REAL = "saeed-5959/celebv_hq_head_talking"
OUT_MANIFEST = os.path.join("data", "modern", "modern_manifest.csv")
MODERN_DIR = os.path.join("data", "modern")
VIDEOS_DIR = os.path.join("data", "modern", "videos")


def parse_args():
    parser = argparse.ArgumentParser(description="Download modern deepfake sample clips")
    parser.add_argument("--token", type=str, default=None, help="HuggingFace access token")
    parser.add_argument("--n-per-class", type=int, default=25, help="Clips per class (default: 25)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    return parser.parse_args()


def has_valid_audio_and_video(file_path):
    try:
        clip = VideoFileClip(file_path)
        has_aud = (clip.audio is not None)
        dur = clip.duration
        clip.close()
        return has_aud and dur >= 2.0
    except Exception:
        return False


def main():
    args = parse_args()
    token = args.token or os.environ.get("HF_TOKEN") or get_token()

    os.makedirs(os.path.join(VIDEOS_DIR, "real"), exist_ok=True)
    os.makedirs(os.path.join(VIDEOS_DIR, "fake"), exist_ok=True)

    api = HfApi(token=token)
    print("Listing files from HuggingFace repositories...")
    fake_files = [f for f in api.list_repo_files(repo_id=REPO_FAKE, repo_type="dataset") if f.endswith(".mp4")]
    real_files = [f for f in api.list_repo_files(repo_id=REPO_REAL, repo_type="dataset") if f.endswith(".mp4")]

    print(f"Available Fake clips: {len(fake_files)}, Real clips: {len(real_files)}")

    random.seed(args.seed)
    random.shuffle(fake_files)
    random.shuffle(real_files)

    manifest_entries = []

    # 1. Download FAKES
    print(f"\n--- Downloading {args.n_per_class} Modern FAKE clips ---")
    fake_count = 0
    for f in fake_files:
        if fake_count >= args.n_per_class:
            break
        parts = f.split("/")
        method = parts[1] if len(parts) > 1 else "Unknown"
        base_name = os.path.splitext(os.path.basename(f))[0]
        clip_id = f"ModernFake_{method}_{base_name}"
        dest_path = os.path.join(VIDEOS_DIR, "fake", f"{clip_id}.mp4")

        try:
            if not os.path.exists(dest_path):
                dl = hf_hub_download(repo_id=REPO_FAKE, filename=f, repo_type="dataset", token=token)
                shutil.copy2(dl, dest_path)

            if not has_valid_audio_and_video(dest_path):
                if os.path.exists(dest_path):
                    os.remove(dest_path)
                continue

            manifest_entries.append({
                "clip_id": clip_id,
                "video_path": os.path.abspath(dest_path),
                "label": "fake",
                "source": f"TalkingHeadBench ({method})",
            })
            fake_count += 1
            print(f"  [{fake_count:02d}/{args.n_per_class}] Downloaded fake: {clip_id}")
        except Exception as e:
            print(f"  Failed on {f}: {e}")
            continue

    # 2. Download REALS
    print(f"\n--- Downloading {args.n_per_class} Modern REAL clips ---")
    real_count = 0
    for r in real_files:
        if real_count >= args.n_per_class:
            break
        base_name = os.path.splitext(os.path.basename(r))[0]
        clip_id = f"ModernReal_CelebVHQ_{base_name}"
        dest_path = os.path.join(VIDEOS_DIR, "real", f"{clip_id}.mp4")

        try:
            if not os.path.exists(dest_path):
                dl = hf_hub_download(repo_id=REPO_REAL, filename=r, repo_type="dataset", token=token)
                shutil.copy2(dl, dest_path)

            if not has_valid_audio_and_video(dest_path):
                if os.path.exists(dest_path):
                    os.remove(dest_path)
                continue

            manifest_entries.append({
                "clip_id": clip_id,
                "video_path": os.path.abspath(dest_path),
                "label": "real",
                "source": "CelebV-HQ (TalkingHead)",
            })
            real_count += 1
            print(f"  [{real_count:02d}/{args.n_per_class}] Downloaded real: {clip_id}")
        except Exception as e:
            print(f"  Failed on {r}: {e}")
            continue

    with open(OUT_MANIFEST, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clip_id", "video_path", "label", "source"])
        writer.writeheader()
        writer.writerows(manifest_entries)

    print("\n" + "=" * 70)
    print(f"Modern manifest saved: {OUT_MANIFEST}")
    print(f"Total: {len(manifest_entries)} clips (Real: {real_count}, Fake: {fake_count})")
    print("=" * 70)


if __name__ == "__main__":
    main()
