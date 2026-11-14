"""
Step 8: Extract audio tracks from all downloaded videos.

Reads the same manifest built during video feature extraction, pulls
the audio track out of each video using moviepy (which bundles its
own ffmpeg, so no separate ffmpeg install needed), and saves each as
a .wav file under data/audio/<label>/.

Also writes an updated manifest (data/audio/audio_manifest.csv) that
maps each video to its extracted .wav path and label, ready for the
audio feature extraction step next.

Run from the project root:
    python src/audio/extract_audio.py
"""

import os
import csv
from moviepy import VideoFileClip

VIDEO_MANIFEST_PATH = "data/features/manifest.csv"
AUDIO_ROOT = "data/audio"
AUDIO_MANIFEST_PATH = "data/audio/audio_manifest.csv"


def main():
    if not os.path.exists(VIDEO_MANIFEST_PATH):
        print(f"ERROR: {VIDEO_MANIFEST_PATH} not found. Run batch_extract_features.py first.")
        return

    os.makedirs(os.path.join(AUDIO_ROOT, "real"), exist_ok=True)
    os.makedirs(os.path.join(AUDIO_ROOT, "fake"), exist_ok=True)

    rows = []
    with open(VIDEO_MANIFEST_PATH, newline="") as f:
        reader = list(csv.DictReader(f))

    print(f"Found {len(reader)} videos to extract audio from.\n")

    audio_manifest_rows = []
    failed = []

    for i, row in enumerate(reader, start=1):
        video_path = row["video_path"]
        label = row["label"]
        manip_type = row["manipulation_type"]
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        wav_path = os.path.join(AUDIO_ROOT, label, f"{manip_type}_{video_name}.wav")

        print(f"[{i}/{len(reader)}] {label:5s} | {manip_type:15s} | {os.path.basename(video_path)}")

        try:
            clip = VideoFileClip(video_path)
            if clip.audio is None:
                print("    -> WARNING: no audio track in this video, skipping.")
                failed.append(video_path)
                clip.close()
                continue
            clip.audio.write_audiofile(wav_path, logger=None)
            clip.close()
            audio_manifest_rows.append({
                "video_path": video_path,
                "audio_path": wav_path,
                "label": label,
                "manipulation_type": manip_type,
            })
        except Exception as e:
            print(f"    -> ERROR: {e}")
            failed.append(video_path)

    with open(AUDIO_MANIFEST_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video_path", "audio_path", "label", "manipulation_type"])
        writer.writeheader()
        writer.writerows(audio_manifest_rows)

    print(f"\nDone. Extracted {len(audio_manifest_rows)} audio files.")
    if failed:
        print(f"Failed/skipped {len(failed)}: {failed}")
    print(f"Manifest saved to: {AUDIO_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
