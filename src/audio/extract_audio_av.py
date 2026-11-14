"""
Phase 1, Step 2: Extract .wav audio tracks from every clip in av_manifest.csv.

Reads:  data/audio_visual/av_manifest.csv
Writes: data/audio/real/<clip_id>.wav
        data/audio/fake/<clip_id>.wav
        data/audio/audio_manifest.csv  (original columns + audio_path)

Run from project root:
    python src/audio/extract_audio_av.py
"""

import os
import csv
from moviepy import VideoFileClip

MANIFEST_IN  = os.path.join("data", "audio_visual", "av_manifest.csv")
AUDIO_ROOT   = os.path.join("data", "audio")
MANIFEST_OUT = os.path.join(AUDIO_ROOT, "audio_manifest.csv")


def main():
    if not os.path.exists(MANIFEST_IN):
        print(f"ERROR: {MANIFEST_IN} not found. Run build_av_manifest.py first.")
        return

    os.makedirs(os.path.join(AUDIO_ROOT, "real"), exist_ok=True)
    os.makedirs(os.path.join(AUDIO_ROOT, "fake"), exist_ok=True)

    with open(MANIFEST_IN, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Extracting audio from {len(rows)} clips...\n")

    out_rows = []
    failed   = []

    for i, row in enumerate(rows, 1):
        clip_id    = row["clip_id"]
        video_path = row["video_path"]
        label      = row["label"]
        wav_path   = os.path.join(AUDIO_ROOT, label, f"{clip_id}.wav")

        print(f"[{i:02d}/{len(rows)}] {label:4s} | {clip_id[:60]}")

        try:
            clip = VideoFileClip(video_path)
            if clip.audio is None:
                print("     -> WARNING: no audio track, skipping.")
                failed.append(clip_id)
                clip.close()
                continue
            clip.audio.write_audiofile(wav_path, logger=None)
            clip.close()
            out_rows.append({**row, "audio_path": os.path.abspath(wav_path)})
        except Exception as e:
            print(f"     -> ERROR: {e}")
            failed.append(clip_id)

    fieldnames = ["clip_id", "video_path", "label", "av_category", "audio_path"]
    with open(MANIFEST_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"\nDone. Extracted {len(out_rows)}/{len(rows)} audio files.")
    if failed:
        print(f"Failed/skipped ({len(failed)}): {failed}")
    print(f"Audio manifest: {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
