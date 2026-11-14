"""
Phase 3, Step 2: Extract NLP features from each transcript.

8 features per clip (stdlib only -- no LLM needed):
  1. word_count          -- total words
  2. unique_word_ratio   -- unique words / total words (lexical diversity)
  3. avg_word_length     -- mean characters per word
  4. sentence_count      -- sentences split on [.!?]
  5. avg_words_per_sent  -- words / sentences
  6. char_entropy        -- Shannon entropy over character frequency distribution
                           (synthetic speech transcripts often have lower entropy
                            due to less varied phoneme coverage)
  7. punct_density       -- punctuation characters / total characters
  8. digit_ratio         -- digit characters / total characters

Writes: data/text/text_features.csv
Columns: clip_id, 8 features, label

Run from project root:
    python src/text/extract_text_features.py
"""

import os
import csv
import math
import string
import re

TRANSCRIPT_MANIFEST = os.path.join("data", "text", "transcript_manifest.csv")
FEATURES_OUT        = os.path.join("data", "text", "text_features.csv")

FEATURE_NAMES = [
    "word_count",
    "unique_word_ratio",
    "avg_word_length",
    "sentence_count",
    "avg_words_per_sent",
    "char_entropy",
    "punct_density",
    "digit_ratio",
]


def shannon_entropy(text):
    """Character-level Shannon entropy (bits). Empty string -> 0."""
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


def extract_features(text):
    """Return list of 8 floats for one transcript string."""
    if not text or not text.strip():
        # Return zero vector for empty/failed transcripts
        return [0.0] * len(FEATURE_NAMES)

    # Tokenise words (lowercase alpha sequences)
    words = re.findall(r"[a-z]+", text.lower())
    word_count = len(words)

    if word_count == 0:
        return [0.0] * len(FEATURE_NAMES)

    unique_word_ratio = len(set(words)) / word_count
    avg_word_length   = sum(len(w) for w in words) / word_count

    # Sentences: split on terminal punctuation
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    sentence_count     = max(len(sentences), 1)
    avg_words_per_sent = word_count / sentence_count

    # Character-level stats on the full text
    text_clean   = text.strip()
    total_chars  = len(text_clean) if text_clean else 1
    char_ent     = shannon_entropy(text_clean)
    punct_chars  = sum(1 for c in text_clean if c in string.punctuation)
    digit_chars  = sum(1 for c in text_clean if c.isdigit())
    punct_density = punct_chars / total_chars
    digit_ratio   = digit_chars / total_chars

    return [
        float(word_count),
        round(unique_word_ratio, 6),
        round(avg_word_length, 6),
        float(sentence_count),
        round(avg_words_per_sent, 6),
        round(char_ent, 6),
        round(punct_density, 6),
        round(digit_ratio, 6),
    ]


def main():
    if not os.path.exists(TRANSCRIPT_MANIFEST):
        print(f"ERROR: {TRANSCRIPT_MANIFEST} not found. Run transcribe.py first.")
        return

    with open(TRANSCRIPT_MANIFEST, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Extracting text features for {len(rows)} transcripts...\n")

    out_rows = []
    for i, row in enumerate(rows, 1):
        clip_id = row["clip_id"]
        text    = row["transcript_text"]
        label   = row["label"]

        feats = extract_features(text)
        preview = text[:60].replace("\n", " ") if text else "(empty)"
        print(f"[{i:02d}/{len(rows)}] {label:4s} | words={int(feats[0]):3d} "
              f"| entropy={feats[5]:.2f} | {preview}")

        out_row = {"clip_id": clip_id}
        for name, val in zip(FEATURE_NAMES, feats):
            out_row[name] = val
        out_row["label"] = label
        out_rows.append(out_row)

    fieldnames = ["clip_id"] + FEATURE_NAMES + ["label"]
    with open(FEATURES_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    real_n = sum(1 for r in out_rows if r["label"] == "real")
    fake_n = len(out_rows) - real_n
    print(f"\nDone. {len(out_rows)} clips ({real_n} real, {fake_n} fake).")
    print(f"Text features saved to: {FEATURES_OUT}")
    print(f"Feature vector size   : {len(FEATURE_NAMES)}")


if __name__ == "__main__":
    main()
