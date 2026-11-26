# VeriSight AI – Phase 4B.1: Missing Modality Verification Report

## Executive Summary

In production deployment, video inputs frequently exhibit missing, corrupt, or non-extractable data channels.
This audit verifies the behavior of the **Dynamic Modality Fallback Router** across all four operational states,
demonstrating how it eliminates the severe failure modes of naive zero-filling.

---

## 1. The Four Operational Availability States

```
                                 [Incoming Media Input]
                                           |
                +--------------------------+--------------------------+
                |                                                     |
         [Audio Stream]                                        [Video Stream]
                |                                                     |
     +----------+----------+                               +----------+----------+
     |                     |                               |                     |
  [Valid]              [Missing]                        [Valid]              [Missing]
     |                     |                               |                     |
     +----------+----------+                               +----------+----------+
                |                                                     |
                +--------------------------+--------------------------+
                                           |
                                [Modality Router]
                                           |
       +--------------------+--------------+--------------+--------------------+
       |                    |                             |                    |
   [State 1]            [State 2]                     [State 3]            [State 4]
Both Available       Visual Only (Mute)            Audio Only (No Face)  Both Missing
       |                    |                             |                    |
  Interaction          Dynamic Routing               Dynamic Routing        ABSTAIN
  Stacking Meta       P_final = P_vis               P_final = P_aud      P_final = None
   (or Max)           (Threshold=0.50)              (Threshold=0.50)    'cannot_assess'
```

---

## 2. Quantitative Verification Across States (Development Cohort, N = 170)

| Operational State | Data Condition | Handling Policy | Accuracy | Bal. Acc. | Recall | Specificity | F1-Score | ROC-AUC | Brier Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **State 1: Both Available** | Video + Audio Present | Interaction Stacking Meta | **76.47%** | **76.47%** | **75.29%** | **77.65%** | **76.19%** | **0.8201** | **0.1843** |
| **State 2A: Audio Missing** | Video Present, Audio Absent | *Naive Zero-Fill ($P_{aud}=0$)* | 61.18% | 61.18% | 25.88% | 96.47% | 40.00% | 0.7113 | 0.2422 |
| **State 2B: Audio Missing** | Video Present, Audio Absent | **Dynamic Visual Fallback** | **62.94%** | **62.94%** | **62.35%** | **63.53%** | **62.72%** | **0.7185** | **0.2170** |
| **State 3A: Video Missing** | Face Missing, Audio Present | *Naive Zero-Fill ($P_{vis}=0$)* | 60.59% | 60.59% | 25.88% | 95.29% | 39.64% | 0.7085 | 0.2520 |
| **State 3B: Video Missing** | Face Missing, Audio Present | **Dynamic Audio Fallback** | **67.65%** | **67.65%** | **62.35%** | **72.94%** | **65.84%** | **0.7171** | **0.2145** |
| **State 4: Both Missing** | No Face + No Audio | **Abstain Policy** | — | — | — | — | — | — | — |

---

## 3. Diagnostic Breakdown by State

### A. State 2: Missing Audio (Silent or Corrupted Stream)
- **The Hazard of Zero-Filling:** Under naive zero-filling ($P_{aud}=0.0$), the meta-learner interprets zero probability as
  irrefutable evidence of authentic human speech. As a consequence, **recall collapses from 75.29% to 25.88%** (missing 63 of 85 fakes!).
- **The Dynamic Routing Solution:** By routing directly to `Visual Config C`, the system achieves **62.94% accuracy, 62.35% recall, and 0.7185 ROC-AUC**, preserving full visual detection capability without penalty.

### B. State 3: Missing Video (Face Tracking Failure or Extreme Occlusion)
- **The Hazard of Zero-Filling:** If missing facial features are zero-filled ($P_{vis}=0.0$), the meta-learner misclassifies visual deepfakes with authentic audio, collapsing recall to **25.88%**.
- **The Dynamic Routing Solution:** Routing directly to the `Audio Classifier` achieves **67.65% accuracy, 62.35% recall, and 0.7171 ROC-AUC**.

### C. State 4: Both Modalities Unavailable
- **Strict Zero-Substitution Prohibition:** In earlier production pipelines (and naive AI prototypes), systems often substituted
  an arbitrary prior (such as $P=0.50$ or $P=0.0$) when input data was unreadable.
- **Verified Policy:** When both modalities fail quality gates, the pipeline returns:
  ```json
  {
    "verdict": "cannot_assess",
    "p_fake": null,
    "confidence": "unreliable",
    "reasons": [
      "Insufficient face tracking (<10 frames with detected face)",
      "Audio stream unavailable or duration < 1.0s"
    ]
  }
  ```
- This guarantees that a corrupted or unprocessable video produces **zero uncalibrated false positives or false negatives**.
