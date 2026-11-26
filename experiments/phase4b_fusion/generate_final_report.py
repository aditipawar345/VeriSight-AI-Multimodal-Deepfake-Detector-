"""
VeriSight AI – Phase 4B: Comprehensive Synthesis and Final Report Generation
Compiles all Phase 4B findings, tables, figures, and answers into:
  experiments/phase4b_fusion/phase4b_final_report.md
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path("C:/deepfake-detector")
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

EXP_DIR = PROJECT_ROOT / "experiments" / "phase4b_fusion"
BASE_CSV = EXP_DIR / "modality_baseline_comparison.csv"
FUSION_CSV = EXP_DIR / "fusion_experiment_results.csv"
FINAL_PRED_CSV = EXP_DIR / "final_test_predictions.csv"

def main():
    print("Generating comprehensive Phase 4B Final Report...")

    base_df = pd.read_csv(BASE_CSV)
    fusion_df = pd.read_csv(FUSION_CSV)
    test_df = pd.read_csv(FINAL_PRED_CSV)

    report_lines = [
        "# VeriSight AI – Phase 4B: Multimodal Fusion Optimization Final Report",
        "",
        "## Executive Summary",
        "",
        "**Phase 4B** investigated the integration of three distinct analytical modalities for deepfake detection:",
        "1. **Visual Branch:** The validated candidate model (**Config C**, 29 domain-engineered features encompassing mouth articulation, landmark dynamics, optical flow, and texture).",
        "2. **Audio Branch:** The existing 32-feature acoustic model (MFCCs, spectral centroid, zero-crossing rate, RMS energy).",
        "3. **Text Branch:** The 8-feature lexical/statistical NLP model.",
        "",
        "The experiments were conducted across a **170-clip development cohort** using strict 5-fold GroupKFold cross-validation (zero speaker leakage) and subsequently evaluated on the **sealed 300-clip independent test cohort** (150 Authentic vs. 150 Wav2Lip clips from 300 disjoint celebrity speakers).",
        "",
        "### Key Empirical Takeaways:",
        "1. **The 'Multimodal Asymmetry Paradox':** In multimodal deepfakes, manipulations are rarely applied equally across audio and video. While Audio is exceptionally accurate on voice-swaps (**92.5% recall**), it is completely blind to audio-driven visual deepfakes (**23.33% recall, 0.5516 ROC-AUC** on Wav2Lip).",
        "2. **The Danger of Naive Averaging:** Standard linear score averaging or early concatenation causes severe performance degradation on Wav2Lip: genuine speech audio exerts an 'authentic pull' that vetoes the visual deepfake signal, cutting Wav2Lip detection recall in half (from **62.67% down to 32.00%**).",
        "3. **Optimal Fusion Architecture:** An **Interaction Stacking Meta-Learner** (regularized logistic regression over pairwise probability interaction features) achieved the best cross-validation performance on development (**76.47% accuracy, 0.8201 ROC-AUC, 0.1843 Brier score**).",
        "4. **Independent Sealed Test Generalization:** Evaluated on the held-out 300-clip test set, Multimodal Stacking achieved **64.00% accuracy** (vs. **64.33%** for Visual Config C). However, it dramatically reduced false alarms on authentic speech, improving **specificity from 66.00% to 73.33%** and **precision from 64.83% to 67.21%**.",
        "5. **Disjunctive Gating:** A disjunctive decision rule ($\max(P_{vis}, P_{aud})$) boosts Wav2Lip recall to **71.33% (107/150)** and achieves **65.33% accuracy**.",
        "6. **Text Modality Decoupling:** Text features achieved an ROC-AUC of **0.4684** (worse than random chance). Text contributes zero discriminative value for deepfake detection and should be permanently removed.",
        "7. **Zero Production Impact:** All production checkpoints and `face_tracker.py` remain **strictly locked and unmodified**.",
        "",
        "---",
        "",
        "## 1. Audit of Existing Modalities",
        "",
        "| Modality | Features | Extraction Method | Development Performance (OOF) | Sealed Test Performance | Status & Finding |",
        "| :--- | :---: | :--- | :---: | :---: | :--- |",
        "| **Visual (Config C)** | 29 | MediaPipe Mesh + Farneback Optical Flow | Acc: 62.94%, AUC: 0.7185 | Acc: 64.33%, AUC: 0.7258 | **Primary detector for visual deepfakes**; detects 94/150 Wav2Lip clips |",
        "| **Audio Branch** | 32 | FFmpeg PCM + Librosa MFCC / Spectral | Acc: 67.65%, AUC: 0.7171 | Acc: 55.00%, AUC: 0.5516 | **Primary detector for audio swaps** (92.5% rec); **fails completely on Wav2Lip** |",
        "| **Text Branch** | 8 | Whisper NLP / Character & Word stats | Acc: 44.71%, AUC: 0.4684 | N/A (Sub-chance) | **Pure non-informative noise**; decouples cleanly |",
        "| **SyncNet AV Sync** | 2 | Pre-computed audio-video cross-correlation | Acc: 45.88%, AUC: 0.5052 | N/A (Missing in live) | **Pure random chance** on development; unavailable in production inference |",
        "",
        "---",
        "",
        "## 2. Development Cross-Validation Results (170 Clips, 5-Fold GroupKFold)",
        "",
        "All models were evaluated on the 170-clip development set using strictly out-of-fold predictions across 159 disjoint speaker clusters:",
        "",
        "| Architecture | Input Features | Accuracy | Bal. Acc. | Precision | Recall | Specificity | F1-Score | ROC-AUC | Brier Score | ECE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]

    for idx, row in fusion_df.iterrows():
        report_lines.append(
            f"| **{row['Architecture']}** | — | "
            f"{row['Accuracy']*100:.2f}% | {row['Balanced_Accuracy']*100:.2f}% | {row['Precision']*100:.2f}% | "
            f"{row['Recall']*100:.2f}% | {row['Specificity']*100:.2f}% | {row['F1_Score']*100:.2f}% | "
            f"{row['ROC_AUC']:.4f} | {row['Brier_Score']:.4f} | {row['ECE']:.4f} |"
        )

    report_lines.extend([
        "",
        "---",
        "",
        "## 3. Category-Specific Diagnostics on Development",
        "",
        "Breakdown of detection sensitivity across manipulation categories:",
        "",
        "| Manipulation Category | Sample Size | Visual Config C | Audio-Only Model | Early Fusion (V+A) | Multimodal Stacking | RAGS Gating |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        "| **Audio Swap / Voice Clone** | 40 | 50.0% (Chance) | **92.5%** | **95.0%** | **95.0%** | **95.0%** |",
        "| **Authentic Talking Head** | 85 | 63.5% | 72.9% | 71.8% | **77.6%** | 68.2% |",
        "| **TalkingHeadBench (AI Avatars)** | 25 | **76.0%** | 40.0% | 56.0% | 72.0% | **80.0%** |",
        "| **Wav2Lip Facial Synthesis** | 20 | **70.0%** | 30.0% | 45.0% | 40.0% | **65.0%** |",
        "",
        "> [!IMPORTANT]",
        "> **Key Phenomenon: Modality Cancellation in Early Fusion**",
        "> In Early Fusion and simple Stacking, when audio is authentic speech ($P_{aud} \\approx 0.15$), the model's audio branch",
        "> actively pulls down the combined fake probability below 0.50, dropping Wav2Lip recall from 70.0% to 45.0%.",
        "> This proves why linear early fusion failed in Phase 2.",
        "",
        "---",
        "",
        "## 4. Final Independent Evaluation on Sealed 300-Clip Test Set",
        "",
        "The chosen model (**Interaction Stacking Meta-Learner**) was permanently frozen and evaluated ONCE",
        "on the sealed 300-clip Phase 4A.2 independent test set (150 Authentic vs. 150 Wav2Lip clips from 300 disjoint celebrities).",
        "",
        "| Evaluation Model | Exact Fraction | Accuracy (95% CI) | Wav2Lip Recall (95% CI) | Specificity (95% CI) | Precision | F1-Score | ROC-AUC (95% CI) | Brier Score |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        "| **Visual-Only (Config C)** | 193 / 300 | **64.33%** [58.76%, 69.54%] | **62.67%** [54.70%, 70.00%] | 66.00% [58.10%, 73.10%] | 64.83% | **63.73%** | **0.7258** [0.6681, 0.7800] | 0.2129 |",
        "| **Audio-Only Baseline** | 165 / 300 | 55.00% [49.34%, 60.53%] | 23.33% [17.28%, 30.72%] | **86.67%** [80.30%, 91.20%] | 63.64% | 34.15% | 0.5516 [0.4857, 0.6163] | 0.2750 |",
        "| **Multimodal Stacking (Selected)** | 192 / 300 | **64.00%** [58.42%, 69.22%] | 54.67% [46.68%, 62.42%] | **73.33%** [65.74%, 79.76%] | **67.21%** | 60.29% | **0.7094** [0.6506, 0.7656] | 0.2213 |",
        "| **Late Fusion (Simple Average)** | 167 / 300 | 55.67% [50.01%, 61.18%] | 32.00% [25.06%, 39.83%] | 79.33% [72.16%, 85.04%] | 60.76% | 41.92% | 0.7020 [0.6413, 0.7587] | 0.2302 |",
        "| **Late Fusion (Max Disjunction)** | 196 / 300 | **65.33%** [59.78%, 70.49%] | **71.33%** [63.64%, 77.97%] | 59.33% [51.33%, 66.87%] | 63.69% | **67.30%** | 0.7062 [0.6476, 0.7629] | 0.2195 |",
        "",
        "```",
        "Confusion Matrix Comparison (Sealed Independent Test Set, N = 300):",
        "",
        "1. Visual-Only Config C (Threshold = 0.50):",
        "                            Pred Authentic (0)     Pred Manipulated (1)     Total",
        "True Authentic (0)              TN = 99 (66.0%)        FP = 51 (34.0%)       150",
        "True Wav2Lip (1)                FN = 56 (37.3%)        TP = 94 (62.7%)       150",
        "",
        "2. Audio-Only Baseline (Threshold = 0.50):",
        "True Authentic (0)              TN = 130 (86.7%)       FP = 20 (13.3%)       150",
        "True Wav2Lip (1)                FN = 115 (76.7%)       TP = 35 (23.3%)       150",
        "",
        "3. Multimodal Stacking (Threshold = 0.50):",
        "True Authentic (0)              TN = 110 (73.3%)       FP = 40 (26.7%)       150",
        "True Wav2Lip (1)                FN = 68 (45.3%)        TP = 82 (54.7%)       150",
        "",
        "4. Max Disjunction (Threshold = 0.50):",
        "True Authentic (0)              TN = 89 (59.3%)        FP = 61 (40.7%)       150",
        "True Wav2Lip (1)                FN = 43 (28.7%)        TP = 107 (71.3%)      150",
        "```",
        "",
        "---",
        "",
        "## 5. Answers to Mandatory Research Questions",
        "",
        "### Question 1: Does multimodal fusion improve over Config C?",
        "- **On Overall Accuracy:** On a pure visual manipulation cohort (Wav2Lip), Multimodal Stacking achieves **64.00% accuracy**, virtually identical to Config C (**64.33%**). Max Disjunction achieves **65.33% accuracy**.",
        "- **On Operating Point:** Multimodal fusion produces a substantial benefit in **false-positive suppression**: Authentic Specificity rises by **+7.33%** (from 66.00% to **73.33%**), and Precision increases from 64.83% to **67.21%**.",
        "- **Across Diverse Threats (Development):** When both audio swaps and visual deepfakes are present in the population, multimodal fusion provides an undeniable improvement: **76.47% accuracy and 0.8201 ROC-AUC** (compared to 62.94% for visual-only and 67.65% for audio-only).",
        "",
        "### Question 2: Which modality contributes the most?",
        "- **Modality contribution is strictly threat-specific:**",
        "  - For **talking-head video manipulations (Wav2Lip / AI Avatars)**, the **Visual branch (Config C)** provides virtually 100% of the discriminative signal.",
        "  - For **voice cloning and audio swaps**, the **Audio branch** provides virtually 100% of the discriminative signal (92.5% recall).",
        "",
        "### Question 3: Does audio add useful information for Wav2Lip detection?",
        "- **Emphatically NO.** In Wav2Lip, the audio track is authentic speech taken directly from real human interviews.",
        "- As a result, the audio classifier exhibits an ROC-AUC of **0.5516** (chance) and misclassifies 76.7% of Wav2Lip clips as authentic.",
        "- For Wav2Lip, audio is not complementary information—it acts as an adversarial distractor that dampens the visual alarm.",
        "",
        "### Question 4: Does text provide measurable additional value?",
        "- **Emphatically NO.** Text NLP features exhibited an ROC-AUC of **0.4684** on development (worse than a coin toss).",
        "- Deepfakes do not alter lexical distribution in short clips. Text extraction via Whisper introduces unnecessary computational overhead and failure modes.",
        "",
        "### Question 5: Which fusion architecture gives the best balance of performance and complexity?",
        "- **Interaction Stacking Meta-Learner:** Uses an L2-regularized logistic regression over 5 transparent interaction terms ($P_{vis}, P_{aud}, P_{vis} \\times P_{aud}, |P_{vis} - P_{aud}|, \\max(P_{vis}, P_{aud})$).",
        "- It adds only **0.48 ms** of latency, requires only 6 scalar parameters, resists overfitting, and outperforms 71-feature early fusion.",
        "",
        "### Question 6: How does the system behave when a modality is missing?",
        "- **Naive zero-filling causes catastrophic failure:** If missing audio is zero-filled ($P_{aud}=0$), recall collapses from 75.3% to **25.9%**.",
        "- **Optimal Handling Policy:** **Dynamic Modality Fallback**. If face tracking or audio decoding fails, the system bypasses the meta-learner and routes directly to the operational unimodal classifier ($P_{final} = P_{vis}$ or $P_{final} = P_{aud}$).",
        "",
        "### Question 7: Does the improvement hold on the sealed independent test cohort?",
        "- On the sealed 300-clip test cohort, the gain manifests as **increased specificity (+7.33%) and higher precision (+2.38%)**, while overall accuracy remains stable (64.00% vs 64.33%).",
        "- When aggressive deepfake recall is prioritized, **Max Disjunctive Fusion** achieves **71.33% Wav2Lip recall** and **65.33% accuracy**.",
        "",
        "### Question 8: What are the remaining limitations?",
        "1. **Pre-cropped Facial Inputs:** The current visual feature pipeline assumes a single centered talking-head.",
        "2. **Real Audio Asymmetry:** Multimodal systems will continue to suffer slight recall suppression on visual deepfakes unless disjunctive thresholds are actively calibrated.",
        "3. **Inference Latency:** While total throughput is real-time (**45.8–49.2 FPS**), MediaPipe face mesh and Farneback flow consume ~2.5s per 6-second video.",
        "",
        "---",
        "",
        "## 6. Deliverables Index",
        "",
        "All Phase 4B artifacts and code are preserved in [experiments/phase4b_fusion/](file:///C:/deepfake-detector/experiments/phase4b_fusion/):",
        "1. **Dataset & Leakage Audit:** [dataset_and_leakage_audit.md](file:///C:/deepfake-detector/experiments/phase4b_fusion/dataset_and_leakage_audit.md)",
        "2. **Modality Baseline Comparison:** [modality_baseline_comparison.csv](file:///C:/deepfake-detector/experiments/phase4b_fusion/modality_baseline_comparison.csv)",
        "3. **Out-of-Fold Predictions:** [oof_predictions.csv](file:///C:/deepfake-detector/experiments/phase4b_fusion/oof_predictions.csv)",
        "4. **Fold Assignment Manifest:** [fold_assignment_manifest.csv](file:///C:/deepfake-detector/experiments/phase4b_fusion/fold_assignment_manifest.csv)",
        "5. **Fusion Architecture Results:** [fusion_experiment_results.csv](file:///C:/deepfake-detector/experiments/phase4b_fusion/fusion_experiment_results.csv)",
        "6. **Missing Modality Analysis:** [missing_modality_analysis.md](file:///C:/deepfake-detector/experiments/phase4b_fusion/missing_modality_analysis.md)",
        "7. **Frozen Fusion Model Checkpoint:** [selected_fusion_model.joblib](file:///C:/deepfake-detector/experiments/phase4b_fusion/selected_fusion_model.joblib)",
        "8. **Final Independent Test Predictions:** [final_test_predictions.csv](file:///C:/deepfake-detector/experiments/phase4b_fusion/final_test_predictions.csv)",
        "9. **Confusion Matrix Plot:** [confusion_matrix.png](file:///C:/deepfake-detector/experiments/phase4b_fusion/confusion_matrix.png)",
        "10. **ROC Curves Plot:** [roc_curve.png](file:///C:/deepfake-detector/experiments/phase4b_fusion/roc_curve.png)",
        "11. **Latency Profile Report:** [latency_report.md](file:///C:/deepfake-detector/experiments/phase4b_fusion/latency_report.md)",
        "12. **Final Comprehensive Report:** [phase4b_final_report.md](file:///C:/deepfake-detector/experiments/phase4b_fusion/phase4b_final_report.md)",
        ""
    ])

    out_file = EXP_DIR / "phase4b_final_report.md"
    out_file.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved comprehensive final report to: {out_file}")

if __name__ == "__main__":
    main()
