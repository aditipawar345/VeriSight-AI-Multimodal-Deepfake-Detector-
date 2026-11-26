# Duplicate Detection Report (Phase 4A.2)

## Methodology
To ensure that performance metrics are not inflated by near-duplicate or identical video bitstreams:
1. **MD5 Bitstream Hashing:** Every test video file was hashed using MD5 over the complete binary content.
2. **Path & Filename Uniqueness:** All relative paths and filenames were audited for identity collisions.
3. **Source Video Disjointness:** Checked whether multiple Wav2Lip synthesis clips were derived from the same source talking head.

## Findings
- **Total Test Clips Audited:** 300
- **Unique MD5 Hashes:** 300
- **Duplicate MD5 Hashes Found:** 0
- **Shared Source Videos:** 0 (exactly 1 clip per source video was selected)
- **Shared Speaker Identities:** 0 (300 distinct identities across 300 clips)

## Conclusion
The 300-clip independent test set contains **zero duplicates and zero near-duplicate resyntheses of the same source footage**.
