# Analysis Plan Phase 11 — Amendment 01: Definition of "Used" Data

**Date:** 2026-10-18  
**Timestamp:** 2026-10-18 20:42:00 local  
**Parent Plan:** Phase 11 Protocol  

---

## 1. Formal Definition of "Used" Data

For the purpose of enforcing identity-disjoint test partitions across all phases (Phases 1–11), a video clip or speaker identity is formally defined as **"used"** if and only if it satisfies at least one of the following criteria:

1. **Model Data:** It entered any model's training, validation, or test dataset in any prior phase (Phases 1–10).
2. **Tuning & Selection:** It was used in any hyperparameter tuning, model selection, or decision threshold calibration.
3. **Reported Metrics:** Its scores, features, or evaluation outcomes were computed and included in any reported benchmark, table, or claims ledger in prior phases.

Clips or identities that were merely enumerated, sampled into prospective candidate manifests (such as the unextracted candidate draw in `data/manifests/new_sampled_clips.csv`), or listed without feature extraction, model exposure, or metric calculation are **not** classified as "used".

---

## 2. Rationale

The original protocol constraint stated that the test pool may contain no identity from any clip used in Phases 1–10. However, the term "used" was ambiguous: it could be interpreted as including candidate manifests that were sampled on disk but never extracted, evaluated, or shown to any learning algorithm. Counting unextracted candidate draws contaminated all 500 FakeAVCeleb speakers, making an identity-disjoint test set mathematically impossible ($n=0$). Clarifying this definition restores methodological integrity while preserving strict protection against data leakage.

---

## 3. Pre-Recount Commitment

This amendment is formally written, dated, and committed before conducting any recount of touched speakers, before building any split manifests, and before any feature extraction or model training in Phase 11.
