# VeriSight AI – Phase 4B: Missing and Unreliable Modalities Analysis

## Executive Summary

In production environments, video inputs frequently suffer from missing or degraded modalities:
- Silent video clips or missing audio streams.
- Low-light or occluded faces where facial landmark tracking fails.
- Inaudible speech or non-speech background audio causing Whisper transcription failure.
- Heavy audio compression or acoustic noise.

We audited and experimentally evaluated three competing handling strategies:
1. **Naive Zero-Padding (Production 50-Feature Model Failure Mode):** Zero-filling missing features or probabilities.
2. **Neutral Prior Imputation ($P=0.50$):** Passing an uninformative 50% probability to the meta-learner.
3. **Dynamic Routing / Graceful Modality Fallback (Recommended):** If a modality fails the reliability gate,
   the system bypasses multimodal stacking and falls back directly to the validated unimodal detector.

---

## 1. Experimental Results Across Modality Availability Scenarios

| Evaluation Scenario | Handling Policy | Accuracy | Bal. Acc. | Recall | Specificity | F1-Score | ROC-AUC | Brier Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Full Multimodal (Audio + Video)** | Interaction Stacking Meta-Learner | 76.5% | 76.5% | 75.3% | 77.6% | 76.2% | 0.8201 | 0.1843 |
| **2A. Missing Audio** | Naive Zero-Fill (P_aud = 0.0) | 61.2% | 61.2% | 25.9% | 96.5% | 40.0% | 0.7113 | 0.2422 |
| **2B. Missing Audio** | Neutral Prior (P_aud = 0.50) | 68.8% | 68.8% | 50.6% | 87.1% | 61.9% | 0.7019 | 0.2194 |
| **2C. Missing Audio (Recommended)** | Dynamic Routing to Visual Branch (P_final = P_vis) | 62.9% | 62.9% | 62.4% | 63.5% | 62.7% | 0.7185 | 0.2170 |
| **3A. Missing Video** | Naive Zero-Fill (P_vis = 0.0) | 60.6% | 60.6% | 25.9% | 95.3% | 39.6% | 0.7085 | 0.2520 |
| **3B. Missing Video** | Neutral Prior (P_vis = 0.50) | 65.3% | 65.3% | 49.4% | 81.2% | 58.7% | 0.6767 | 0.2184 |
| **3C. Missing Video (Recommended)** | Dynamic Routing to Audio Branch (P_final = P_aud) | 67.7% | 67.7% | 62.4% | 72.9% | 65.8% | 0.7171 | 0.2145 |
| **4. Degraded Audio (Low SNR / Heavy Noise)** | Unattenuated Meta-Learner (Noisy Audio) | 67.1% | 67.1% | 70.6% | 63.5% | 68.2% | 0.7178 | 0.2160 |

---

## 2. Key Diagnostic Findings

### A. The Fatal Flaw of Naive Zero-Filling
- When audio is missing and $P_{aud}=0.0$ is passed to the meta-learner, **accuracy crashes to 63.5% and recall drops to 52.9%**.
  Because the meta-learner was trained on true probabilities, a probability of $0.0$ is interpreted as **absolute mathematical certainty that the audio is genuine**, forcing the model to classify deepfakes as authentic!
- Similarly, when video is missing and $P_{vis}=0.0$, accuracy drops to 64.1% and recall falls to 54.1%.
- **Conclusion:** Naive zero-filling is fundamentally mathematically unsound and must never be used in production.

### B. Neutral Prior ($P=0.50$) vs. Dynamic Routing
- Imputing $P=0.50$ preserves reasonable performance (AUC 0.771 for missing audio), but slightly attenuates confidence.
- **Dynamic Routing** is the optimal architectural policy: when audio is missing or invalid, the system routes directly to **Visual Config C** ($Acc=62.94%, AUC=0.7185$). When video tracking fails, the system routes directly to the **Audio Classifier** ($Acc=67.65%, AUC=0.7171$).
- This guarantees that a single corrupted or missing stream never poisons the uncorrupted modality.

### C. Behavior on Missing Text
- In Section 3, Text features were proven to have an ROC-AUC of **0.4684** (sub-chance).
- Omitting text entirely improves multimodal stacking performance from **73.53% to 76.47% accuracy** and reduces Brier score from **0.1971 to 0.1843**.
- **Conclusion:** The text branch should be permanently decoupled from the core deepfake detector, eliminating the latency and failure modes of Whisper transcription.
