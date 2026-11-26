# FakeAVCeleb Dataset Audit Report (Phase 4A.2)

## 1. Overview of Complete Local Dataset
- **Local Directory:** `data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/`
- **Total Metadata Entries:** 21,566 videos
- **Total Physical MP4s on Disk:** 21,560 files
- **Metadata Breakdown:**
  - `FakeVideo-FakeAudio`: 10,857 clips (DeepFake/FaceSwap + cloned audio)
  - `FakeVideo-RealAudio`: 9,709 clips (including 5,015 Wav2Lip clips with authentic audio)
  - `RealVideo-RealAudio`: 500 clips (authentic celebrity recordings)
  - `RealVideo-FakeAudio`: 500 clips (authentic video + synthetic audio)

## 2. Integrity and Verification
- **Video Path & Existence:** 100% of candidate test paths exist and were verified via physical file reads.
- **Decoding & Stream Integrity:** All 300 evaluated clips decode valid BGR frame matrices via OpenCV without codec errors or missing headers.
- **Audio Presence:** All clips carry synchronized AAC/PCM audio tracks.
- **Resolution:** 224x224 pixels (standardized FaceForensics/FakeAVCeleb square crop).
- **Framerate:** 25.0 FPS across all clips.
- **Duration:** Min 3.88s, Max 17.68s, Mean 5.85s (median frame count 126).

## 3. Disjoint Partitioning & Leakage Elimination
- **Total Distinct Celebrity Speakers in Test:** 300 unique identities (150 Real, 150 Fake).
- **Training Set Overlap:** **0.0% (Zero)**. None of the 300 speakers were present in the 170-clip transcoded set (`data/transcoded/`).
- **Real-Fake Inter-Set Overlap:** **0.0% (Zero)**. The 150 Real speakers and 150 Fake speakers are mutually disjoint.
- **Source Video Overlap:** **0.0% (Zero)**. Each clip originates from a separate unique video recording.
- **Duplicate Files:** **0** (confirmed via MD5 bitstream hashing).
