"""
Phase 3, Step 1: Transcribe audio from all 80 clips using Whisper (base model).

Reads:  data/audio/audio_manifest.csv  (has audio_path per clip)
Writes: data/text/transcripts/<clip_id>.txt
        data/text/transcript_manifest.csv

NOTE: ffmpeg is not on the system PATH so we cannot pass file paths to
whisper.transcribe() directly. Instead, we load each WAV with librosa
(already installed, no ffmpeg needed) at 16 kHz and pass the numpy
float32 array to whisper.transcribe() -- which accepts either a path
OR a pre-loaded numpy array. This is the supported workaround.

Run from project root:
    python src/text/transcribe.py
"""

import os
import csv
import numpy as np
import librosa
import whisper

AUDIO_MANIFEST  = os.path.join("data", "audio", "audio_manifest.csv")
TRANSCRIPT_DIR  = os.path.join("data", "text", "transcripts")
MANIFEST_OUT    = os.path.join("data", "text", "transcript_manifest.csv")

WHISPER_MODEL   = "base"
SAMPLE_RATE     = 16000   # Whisper requires 16 kHz


def load_audio_numpy(wav_path):
    """Load a WAV with librosa and return a float32 numpy array at 16 kHz."""
    audio, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)


def main():
    if not os.path.exists(AUDIO_MANIFEST):
        print(f"ERROR: {AUDIO_MANIFEST} not found. Run extract_audio_av.py first.")
        return

    with open(AUDIO_MANIFEST, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Loading Whisper '{WHISPER_MODEL}' model...")
    model = whisper.load_model(WHISPER_MODEL)
    print(f"Model loaded. Transcribing {len(rows)} clips...\n")

    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)

    out_rows = []
    failed   = []

    for i, row in enumerate(rows, 1):
        clip_id    = row["clip_id"]
        audio_path = row["audio_path"]
        label      = row["label"]
        category   = row["av_category"]

        print(f"[{i:02d}/{len(rows)}] {label:4s} | {clip_id[:55]}")

        txt_path = os.path.join(TRANSCRIPT_DIR, f"{clip_id}.txt")

        try:
            # Load via librosa -> numpy array (avoids ffmpeg PATH requirement)
            audio_array = load_audio_numpy(audio_path)
            result = model.transcribe(audio_array, language="en", fp16=False)
            text   = result["text"].strip()

            with open(txt_path, "w", encoding="utf-8") as tf:
                tf.write(text)

            preview = text[:80].replace("\n", " ")
            print(f"       -> \"{preview}{'...' if len(text) > 80 else ''}\"")

            out_rows.append({
                "clip_id":         clip_id,
                "transcript_path": os.path.abspath(txt_path),
                "transcript_text": text,
                "label":           label,
                "av_category":     category,
            })
        except Exception as e:
            print(f"       -> ERROR: {e}")
            failed.append(clip_id)

    fieldnames = ["clip_id", "transcript_path", "transcript_text", "label", "av_category"]
    with open(MANIFEST_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    real_n = sum(1 for r in out_rows if r["label"] == "real")
    fake_n = len(out_rows) - real_n
    print(f"\nDone. Transcribed {len(out_rows)}/{len(rows)} clips ({real_n} real, {fake_n} fake).")
    if failed:
        print(f"Failed ({len(failed)}): {failed}")
    print(f"Transcript manifest: {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
