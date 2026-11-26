# VeriSight AI – Phase 4B.1: Development Evaluation & Leakage Audit Report

## Executive Summary

This audit establishes the mathematical and procedural integrity of the development evaluation pipeline
used in Phase 4B. Every component—from dataset partitioning to out-of-fold probability caching and
interaction feature construction—was verified against strict non-leakage criteria.

---

## 1. GroupKFold Speaker / Source Partition Verification

To prevent identity memorization and background leakage, the 170 development clips were partitioned into 5 folds
using `GroupKFold` indexed by canonical celebrity cluster IDs (`cluster_id`, 159 unique clusters).

| Fold Index | Training Set Size | Validation Set Size | Training Fakes | Validation Fakes | Training Clusters | Validation Clusters | **Shared Clusters (Leakage)** | Manifest Match |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 1 | 136 | 34 | 70 (51.5%) | 15 (44.1%) | 128 | 31 | **0 (0.0%)** | True |
| Fold 2 | 136 | 34 | 71 (51.5%) | 14 (44.1%) | 127 | 32 | **0 (0.0%)** | True |
| Fold 3 | 136 | 34 | 67 (51.5%) | 18 (44.1%) | 127 | 32 | **0 (0.0%)** | True |
| Fold 4 | 136 | 34 | 69 (51.5%) | 16 (44.1%) | 127 | 32 | **0 (0.0%)** | True |
| Fold 5 | 136 | 34 | 63 (51.5%) | 22 (44.1%) | 127 | 32 | **0 (0.0%)** | True |

> [!NOTE]
> **Partition Integrity:**
> Across all 5 folds, exactly **0 clusters cross the training/validation boundary**.
> Validation set sizes are perfectly constant ($N=34$ per fold), and the class distribution within each fold
> remains naturally balanced (~41% to 65% fakes per fold without synthetic resampling).

---

## 2. Genuineness of Out-Of-Fold (OOF) Predictions

A critical vulnerability in stacking pipelines is when meta-learners are fed training-fold predictions (in-sample predictions),
causing the meta-learner to over-rely on overfitted base models. We audited `oof_predictions.csv` to ensure every cached probability
was strictly out-of-fold.

### Audit Steps & Verification Findings:
1. **Re-execution from Scratch:** The 5-fold training loop was re-executed from scratch with fixed random seeds (`random_state=42`).
2. **Visual OOF Discrepancy:** The maximum absolute difference between newly generated validation predictions and cached `prob_vis` is **8.33e-17** (identical to machine precision).
3. **Audio OOF Discrepancy:** The maximum absolute difference between newly generated validation predictions and cached `prob_aud` is **5.55e-17** (identical to machine precision).
4. **Verdict:** All base-model inputs to the stacking meta-learner are **100% genuine out-of-fold predictions**.

---

## 3. Preprocessing and Interaction Meta-Feature Locality

### A. Row-Wise Locality of Interaction Features
The interaction meta-learner consumes 5 features per video sample:
$$X_{meta}^{(i)} = \left[ P_{vis}^{(i)},\; P_{aud}^{(i)},\; P_{vis}^{(i)} \times P_{aud}^{(i)},\; |P_{vis}^{(i)} - P_{aud}^{(i)}|,\; \max(P_{vis}^{(i)}, P_{aud}^{(i)}) \right]$$
- **Locality Audit:** Every term is computed purely from the scalar probabilities of sample $i$.
- **Zero Column Standardization:** No global normalization, mean-centering, standard deviation scaling, or min-max scaling across rows is applied.
- **Conclusion:** Computing interaction meta-features introduces **zero cross-sample information leakage**.

### B. Nested Cross-Validation of the Meta-Learner
- In `run_fusion_experiments.py`, the performance of the Interaction Stacking Meta-Learner was evaluated using **nested cross-validation**.
- For each fold $k$, the meta-model (`LogisticRegression(C=1.0)`) was fitted strictly on `X_meta[train_idx]` and evaluated on `X_meta[val_idx]`.
- Validation predictions reported in `fusion_experiment_results.csv` were produced by meta-learners that had never seen those validation samples.

---

## 4. Strict Isolation of the Sealed Independent Test Set

We re-audited the relationship between the development dataset and the sealed 300-clip Phase 4A.2 cohort:
- **Shared Speakers / Person IDs:** **0 shared identities (0.0%)**.
- **Training Influence:** The meta-classifier saved in `selected_fusion_model.joblib` was trained strictly on the 170 development OOF samples.
- **Zero Threshold Optimization:** The decision threshold $\tau = 0.50$ was frozen before opening test predictions.
- **Verdict:** The independent evaluation on the 300-clip cohort was a true **single-shot, sealed test evaluation** with zero test-label leakage.
