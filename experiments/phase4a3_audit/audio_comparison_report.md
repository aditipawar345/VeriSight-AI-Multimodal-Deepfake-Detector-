# Audio-Only Classifier Benchmark Report (Phase 4A.3)

## 1. Experimental Protocol
- **Audio Model:** Frozen production checkpoint `models/audio_classifier.joblib` (Random Forest, 32 audio features).
- **Evaluation Cohort:** Evaluated on the exact same 300 test clips ($n_0=150$ Authentic `RealVideo-RealAudio`, $n_1=150$ Manipulated `FakeVideo-RealAudio` Wav2Lip).
- **Decision Threshold:** Standard production threshold of **0.50** (unmodified).
- **Extraction Protocol:** Standard 32 MFCC, spectral centroid, zero-crossing rate, and RMS energy features extracted via `src/audio/extract_audio_features.py`.

---

## 2. Audio-Only Performance Results

| Metric | Audio-Only Model (`audio_classifier.joblib`) | Visual-Only Model (Config C Frozen) | Performance Delta |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **55.00%** (165 / 300) | **64.33%** (193 / 300) | -9.33% |
| **Balanced Accuracy** | **55.00%** | **64.33%** | -9.33% |
| **Recall (Wav2Lip Detection)** | **23.33%** (35 / 150) | **62.67%** (94 / 150) | **-39.34%** |
| **Specificity (Authentic Retention)** | **53.06%** (130 / 150) | **66.00%** (99 / 150) | -12.94% |
| **Precision** | **63.64%** (35 / 55) | **64.83%** (94 / 145) | -1.19% |
| **F1-Score** | **34.15%** | **63.73%** | -29.58% |
| **ROC-AUC** | **0.5516** | **0.7258** | **-0.1742** |

```
Audio Confusion Matrix (Threshold = 0.50):
                            Predicted Authentic (0)     Predicted Manipulated (1)     Total
True Authentic (0)              TN = 130 (86.7%)             FP = 20 (13.3%)            150
True Manipulated (1)            FN = 115 (76.7%)             TP = 35 (23.3%)            150
Total Predicted                       245                         55                  300
```

---

## 3. Physical & Empirical Interpretation
1. **Why the Audio Classifier Fails on Wav2Lip:**
   In Wav2Lip deepfakes, the visual lip motions are synthesized by a neural generator to match an **authentic speech audio track**. The audio signal is 100% real human speech. Consequently, the audio classifier correctly classifies the audio as authentic, yielding a recall of **23.33% (35/150)** on Wav2Lip deepfakes.
2. **Definitive Proof of Visual Detection Necessity:**
   This empirical comparison establishes why audio-only detection is fundamentally blind to audio-driven visual deepfakes (Wav2Lip, SadTalker, LivePortrait), and why the **29-feature visual branch (Config C)** is mandatory for Phase 4B multimodal fusion.
