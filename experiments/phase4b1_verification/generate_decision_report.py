"""
VeriSight AI – Phase 4B.1: Architecture Decision and Operational Recommendation
Synthesizes:
  - Detailed operational trade-offs (Balanced vs. High-Recall vs. Low-FP)
  - Paired bootstrap findings and statistical significance
  - Strategic recommendation for Config C, Interaction Stacking, and Max Disjunction
  - Roadmap of required additional datasets
Generates:
  - experiments/phase4b1_verification/architecture_decision_report.md
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path("C:/deepfake-detector")
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

EXP4B1_DIR = PROJECT_ROOT / "experiments" / "phase4b1_verification"
OUT_MD = EXP4B1_DIR / "architecture_decision_report.md"
BOOT_CSV = EXP4B1_DIR / "paired_bootstrap_comparison.csv"

def main():
    print("=" * 80)
    print("VeriSight AI – Phase 4B.1: Generating Architecture Decision Report")
    print("=" * 80)

    boot_df = pd.read_csv(BOOT_CSV)

    report_lines = [
        "# VeriSight AI – Phase 4B.1: Fusion Architecture Decision & Recommendation Report",
        "",
        "## Executive Summary",
        "",
        "Phase 4B.1 subjected the three candidate architectures to paired statistical significance testing (5,000 bootstrap iterations),",
        "missing modality fallback verification, computational profiling, and operational trade-off analysis across both the",
        "**170-clip development cohort** and the **sealed 300-clip independent test cohort**.",
        "",
        "### Core Architectures Under Review:",
        "1. **Visual-Only Config C (29 Domain Features):** Pure computer-vision detector analyzing lip dynamics, landmark jitter, optical flow, and texture.",
        "2. **Interaction Stacking Meta-Learner:** Regularized $L_2$ logistic regression meta-model combining visual and audio probabilities via pairwise interaction terms.",
        "3. **Late Fusion Max Disjunction:** Disjunctive rule ($\max(P_{vis}, P_{aud})$) declaring a clip synthetic if either modality triggers.",
        "",
        "---",
        "",
        "## 1. Operational Trade-Off Matrix (Sealed Independent Test Set, N = 300)",
        "",
        "On the independent test cohort (150 Authentic vs. 150 Wav2Lip clips with authentic speech audio):",
        "",
        "| Architecture | TP (Fake Detected) | FP (False Alarms) | TN (Real Preserved) | FN (Missed Deepfakes) | Accuracy | Wav2Lip Recall | Specificity | Precision | F1-Score | ROC-AUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        "| **Visual Config C** | 94 | 51 | 99 | 56 | **64.33%** | 62.67% | 66.00% | 64.83% | 63.73% | **0.7258** |",
        "| **Interaction Stacking** | 82 | **40** | **110** | 68 | 64.00% | 54.67% | **73.33%** | **67.21%** | 60.29% | 0.7094 |",
        "| **Max Disjunction** | **107** | 61 | 89 | **43** | **65.33%** | **71.33%** | 59.33% | 63.69% | **67.30%** | 0.7062 |",
        "",
        "### Optimal Deployment Scenarios by Operational Objective:",
        "",
        "1. **Scenario A: Prioritizing Minimum False Positives (Content Moderation / Social Media Publishing)**",
        "   - **Recommended Architecture:** **Interaction Stacking Meta-Learner**",
        "   - *Rationale:* Produces **21.6% fewer false alarms** (40 vs. 51 FP). When genuine users post authentic talking-head videos,",
        "     the audio confirmation reduces erroneous flags, raising authentic specificity to **73.33%** (vs. 66.00% for Visual-only).",
        "",
        "2. **Scenario B: Prioritizing Maximum Threat Recall (Forensic Triage / Security Screening / Law Enforcement)**",
        "   - **Recommended Architecture:** **Late Fusion Max Disjunction**",
        "   - *Rationale:* Catches **13 more Wav2Lip deepfakes** than Visual-only (107 vs. 94, **71.33% recall**) and reduces missed deepfakes",
        "     from 56 to 43 (-23.2% FN). When a single modality shows strong evidence of tampering, the system refuses to let authentic audio veto the alarm.",
        "",
        "3. **Scenario C: Prioritizing Balanced Standalone Simplicity (Zero Audio Dependency)**",
        "   - **Recommended Architecture:** **Visual-Only Config C**",
        "   - *Rationale:* Achieves **64.33% accuracy, 62.67% recall, 66.00% specificity, and the highest continuous ROC-AUC (0.7258)**.",
        "     It operates completely independently of audio codecs, transcription engines, or acoustic noise.",
        "",
        "---",
        "",
        "## 2. Paired Bootstrap Statistical Significance (5,000 Iterations)",
        "",
        "| Paired Comparison | Metric | Delta (A - B) | 95% Bootstrap CI | Empirical p-value | Statistically Significant? |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
        "| **Visual Config C vs. Interaction Stacking** | Accuracy | +0.0033 | [-0.0400, +0.0433] | 0.9264 | No (Parity) |",
        "| | Wav2Lip Recall | **+0.0800** | **[+0.0245, +0.1400]** | **0.0064** | **Yes (Visual catches +12 more fakes)** |",
        "| | Specificity | **-0.0733** | **[-0.1316, -0.0195]** | **0.0116** | **Yes (Stacking has +11 fewer false alarms)** |",
        "| | F1-Score | +0.0343 | [-0.0115, +0.0818] | 0.1348 | No |",
        "| | ROC-AUC | +0.0163 | [-0.0104, +0.0432] | 0.2232 | No |",
        "| **Visual Config C vs. Max Disjunction** | Accuracy | -0.0100 | [-0.0433, +0.0200] | 0.5792 | No |",
        "| | Wav2Lip Recall | **-0.0867** | **[-0.1353, -0.0440]** | **0.0002** | **Yes (Max catches +13 more fakes)** |",
        "| | Specificity | **+0.0667** | **[+0.0305, +0.1088]** | **0.0002** | **Yes (Config C has +10 fewer false alarms)** |",
        "| | F1-Score | **-0.0357** | **[-0.0712, -0.0038]** | **0.0292** | **Yes (Max has higher F1: 67.3% vs 63.7%)** |",
        "| | ROC-AUC | +0.0195 | [-0.0083, +0.0470] | 0.1656 | No |",
        "| **Interaction Stacking vs. Max Disjunction** | Accuracy | -0.0133 | [-0.0568, +0.0300] | 0.6016 | No |",
        "| | Wav2Lip Recall | **-0.1667** | **[-0.2288, -0.1103]** | **0.0002** | **Yes (Max catches +25 more fakes)** |",
        "| | Specificity | **+0.1400** | **[+0.0854, +0.2000]** | **0.0002** | **Yes (Stacking has +21 fewer false alarms)** |",
        "| | F1-Score | **-0.0700** | **[-0.1202, -0.0226]** | **0.0024** | **Yes (Max has higher F1)** |",
        "| | ROC-AUC | +0.0032 | [-0.0046, +0.0109] | 0.4072 | No |",
        "",
        "---",
        "",
        "## 3. Answers to Architecture Decision Prompts",
        "",
        "### A. Does Interaction Stacking offer a measurable advantage?",
        "- **Yes, in specific operational contexts:**",
        "  - Across diverse threats (Development), it is the **top-performing model overall**, improving accuracy from **62.94% to 76.47%** and ROC-AUC from **0.7185 to 0.8201**.",
        "  - On pure Wav2Lip deepfakes, its advantage is a **statistically significant +7.33% gain in authentic specificity** ($p=0.0116$) and a reduction in false alarms.",
        "  - It does **not** improve Wav2Lip recall over Config C because authentic speech audio exerts an authentic dampening effect.",
        "",
        "### B. Is Max Disjunction useful as a high-recall experimental alternative?",
        "- **Yes, decisively:**",
        "  - Max Disjunction achieved **71.33% Wav2Lip recall** (catching 107 of 150 deepfakes) with a statistically significant lead over Visual Config C (+8.67%, $p=0.0002$) and Stacking (+16.67%, $p=0.0002$).",
        "  - Its F1-score (**67.30%**) is the highest of all evaluated models on the sealed test cohort.",
        "  - It is the ideal high-recall configuration for triage environments where missing deepfakes carries extreme cost.",
        "",
        "### C. Does Config C remain the best general-purpose visual branch for Wav2Lip?",
        "- **Yes.** Visual Config C remains the single most robust, balanced visual detector:",
        "  - It achieves **64.33% accuracy, 62.67% recall, 66.00% specificity, and the highest test ROC-AUC (0.7258)**.",
        "  - It requires no audio track, is immune to audio manipulation tricks, and serves as the indispensable anchor for both Stacking and Max Disjunction.",
        "",
        "### D. Which architecture should remain experimental?",
        "- **Both Multimodal Stacking and Max Disjunction must remain strictly EXPERIMENTAL.**",
        "- Neither should replace production models at this stage:",
        "  - The production application (`predict.py` and `final_model.joblib`) remains locked and unchanged.",
        "  - Production deployment should only occur after validation on in-the-wild full-body scenes and multi-speaker datasets.",
        "",
        "---",
        "",
        "## 4. Required Additional Independent Datasets",
        "",
        "Before considering production deployment of multimodal fusion, external evaluation on three specific dataset categories is mandatory:",
        "1. **Diverse Generative Avatars:**",
        "   - EMO (Emote Portrait Alive), SadTalker, DreamTalk, and Hallo2 under wild conditions.",
        "2. **In-the-Wild Video Formats:**",
        "   - Non-pre-cropped videos with variable camera motion, off-center faces, and multi-speaker interviews (VoxCeleb2, In-the-Wild Deepfake Benchmark).",
        "3. **Combined Audio-Visual Tampering:**",
        "   - Videos where BOTH the video is manipulated by Wav2Lip AND the audio is synthesized by ElevenLabs / VALL-E.",
        "",
        "---",
        "",
        "## 5. Summary of Deliverables",
        "",
        "All Phase 4B.1 deliverables are preserved in [experiments/phase4b1_verification/](file:///C:/deepfake-detector/experiments/phase4b1_verification/):",
        "1. **Development Leakage Verification:** [development_leakage_verification.md](file:///C:/deepfake-detector/experiments/phase4b1_verification/development_leakage_verification.md)",
        "2. **Paired Bootstrap Comparisons:** [paired_bootstrap_comparison.csv](file:///C:/deepfake-detector/experiments/phase4b1_verification/paired_bootstrap_comparison.csv)",
        "3. **Missing Modality Verification:** [missing_modality_verification.md](file:///C:/deepfake-detector/experiments/phase4b1_verification/missing_modality_verification.md)",
        "4. **Latency Consistency Report:** [latency_consistency_report.md](file:///C:/deepfake-detector/experiments/phase4b1_verification/latency_consistency_report.md)",
        "5. **Architecture Decision Report:** [architecture_decision_report.md](file:///C:/deepfake-detector/experiments/phase4b1_verification/architecture_decision_report.md)",
        ""
    ]

    OUT_MD.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved architecture decision report to: {OUT_MD}")

if __name__ == "__main__":
    main()
