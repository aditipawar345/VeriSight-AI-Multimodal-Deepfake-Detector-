# Analysis Plan Amendment 01 — Task 5 V2 SyncNet Protocol

**Date:** 2026-10-12 (21:28:23)  
**Timing Notice:** Written after Tasks 1–4 results were known.  
**Target:** Task 5 V2 (SyncNet Audio-Visual Consistency)  
**Parent Document:** `docs/analysis_plan_phase8.md` (SHA-256: `4fdb65ab1761ae33c68da93122bfb9be1b0f11f7ac5d8ba91fe3dffbf6473dd5`)

---

## 1. Provenance, Repository License & Weights Terms of Use

- **Repository:** `https://github.com/joonson/syncnet_python`
- **Software License:** MIT License (full text quoted in Section 5).
- **Model Weights:**
  - `syncnet_v2.model`: 52.0 MB (SHA-256 to be verified post-download).
  - `sfd_face.pth`: 85.7 MB (SHA-256 to be verified post-download).
- **Weights Host & Live Terms of Use:**
  - **Live URL:** `http://www.robots.ox.ac.uk/~vgg/software/lipsync/`
  - **Access Date:** 2026-10-12
  - **Exact Verbatim Terms:**
    > *"The model can be used for research purposes under Creative Commons Attribution License. Please cite [1] if you make use of the software."*
    > Citation [1]: J. S. Chung, A. Zisserman, *Out of time: automated lip sync in the wild*, Workshop on Multi-view Lip-reading, ACCV, 2016.

---

## 2. Audio-Visual Manipulation Methods & Ground Truth Arms

In the prospective 600-clip balanced dataset (300 genuine real, 300 fake), the fake manipulation arms and their generator methods are:

1. **`RVfAu` (RealVideo-FakeAudio)** ($n=75$ total: 20 existing transcoded + 55 newly sampled):
   - **Generation Method:** Real-Time Voice Cloning (**RTVC / SV2TTS**).
   - Genuine face video has synthetic cloned audio spliced on without lip modification.
   - Ground truth audio-visual correspondence is broken.

2. **`FVrAu` (FakeVideo-RealAudio)** ($n=150$ total: 20 existing transcoded + 130 newly sampled):
   - **Existing Transcoded Pool ($n=20$):**
     - Wav2Lip: 10 clips
     - FSGAN: 8 clips
     - Faceswap: 2 clips
   - **Newly Sampled Pool ($n=130$):**
     - Wav2Lip: 67 clips
     - FSGAN: 53 clips
     - Faceswap: 10 clips
   - **Combined Total ($n=150$):**
     - `FVrAu-Wav2Lip`: $n = 77$
     - `FVrAu-FSGAN`: $n = 61$
     - `FVrAu-Faceswap`: $n = 12$
     - Total: $77 + 61 + 12 = 150$ clips.

3. **`FVfAu` (FakeVideo-FakeAudio)** ($n=75$ total: 20 existing transcoded + 55 newly sampled):
   - Face synthesis combined with voice cloning.

4. **`RVrRA` (RealVideo-RealAudio)** ($n=300$ total: 60 existing transcoded + 240 newly sampled):
   - Genuine VoxCeleb video and audio recordings.

---

## 3. Pre-Registered Direction & AUC Convention

### Single Unified Metric Convention:
**The fake class is defined as exhibiting LOWER sync confidence.**
- When computing `roc_auc_score(y_true, -confidence)` where `y_true = 1` for fake and `0` for real:
  - An AUC $> 0.50$ means fakes exhibit lower synchronization confidence than real speech (successful detection).
  - An AUC $< 0.50$ means fakes exhibit higher synchronization confidence than real speech.

### Expected Outcomes per Arm:
1. **`RVfAu` (RTVC) vs Genuine Real ($n=75$ fake, $n=300$ real):**
   - **Expected AUC:** **$> 0.50$** (fakes have lower sync confidence due to voice replacement onto independent speech).
2. **`FVrAu-Wav2Lip` vs Genuine Real ($n=77$ fake, $n=300$ real):**
   - **Expected AUC:** **$\le 0.50$** (fakes have equal or higher sync confidence than real speech because Wav2Lip is an explicit optimization network trained to minimize sync loss; it can over-synchronize relative to natural human speech).
3. **`FVrAu-FSGAN` vs Genuine Real ($n=61$ fake, $n=300$ real):**
   - **Expected AUC:** **$\approx 0.50$** (near chance; FSGAN transfers face identity while preserving original lip movements).
4. **`FVrAu-Faceswap` vs Genuine Real ($n=12$ fake, $n=300$ real):**
   - **Expected AUC:** **$\approx 0.50$** (near chance; mouth shape and lip sync are largely preserved).

---

## 4. Statistical Testing Protocol

- **Evaluation:** Two-sample stratified cluster bootstrap (2,000 resamples over union speaker clusters).
  - Fakes and reals are distinct video clips (not pairs).
  - Sampling resamples entire speaker clusters separately within each class to preserve intra-speaker dependence.
- **System Constraint:** Uses `get_ffmpeg_binary()` path directly to avoid shell PATH dependencies on Windows.

---

## 5. Full Verbatim LICENSE Text from `syncnet_python`

```
Copyright (c) 2016-present Joon Son Chung.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
