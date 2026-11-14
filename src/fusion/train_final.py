"""
Phase 7, Item 2: Final Training Script.

Trains on data/transcoded/fusion_features_transcoded.csv (170 clips) with RandomForest:
  - n_estimators=200, class_weight="balanced", random_state=42
  - Ablation check: compares Audio+Video+Text (48 feats) vs Audio+Video only (40 feats)
    using transcoded leave-one-generator-out (LOGO) balanced accuracy.
    Pre-registered rule: Keep text features ONLY if they do not lower LOGO balanced accuracy.
  - Decision threshold: selected from out-of-fold predicted probabilities to maximize balanced accuracy.
  - Abstain margin: prints margin vs coverage/accuracy table from out-of-fold probabilities.
  - Saves: models/final_model.joblib and models/final_model_meta.json.
"""

import os
import sys
import json
import math
import datetime
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, confusion_matrix

from src.config import FINAL_MODEL_PATH, FINAL_META_PATH, TRANSCODED_DIR

TRANSCODED_CSV = TRANSCODED_DIR / "fusion_features_transcoded.csv"

def wilson_score_interval(successes, total, confidence=0.95):
    if total == 0:
        return 0.0, 0.0, 0.0
    z = 1.95996
    p = successes / total
    denom = 1 + (z**2) / total
    center = (p + (z**2) / (2 * total)) / denom
    margin = (z * math.sqrt((p * (1 - p) / total) + (z**2) / (4 * total**2))) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)

def evaluate_logo(df, feature_cols):
    df_fakeav = df[df["corpus"] == "FakeAVCeleb"].copy()
    df_mod_real = df[(df["corpus"] == "CelebV-HQ") & (df["label"] == "real")].copy()
    df_mod_fake = df[(df["corpus"] == "TalkingHeadBench") & (df["label"] == "fake")].copy()
    df_mod_fake["generator"] = df_mod_fake["clip_id"].apply(lambda cid: cid.split("_")[1])
    generators = sorted(df_mod_fake["generator"].unique())

    logo_records = []
    for gen in generators:
        fakes_heldout = df_mod_fake[df_mod_fake["generator"] == gen]
        fakes_train = df_mod_fake[df_mod_fake["generator"] != gen]

        df_train = pd.concat([df_fakeav, df_mod_real, fakes_train], ignore_index=True)
        X_tr = df_train[feature_cols].values
        y_tr = (df_train["label"] == "fake").astype(int).values

        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
        rf.fit(X_tr, y_tr)

        preds_fake = rf.predict(fakes_heldout[feature_cols].values)
        preds_real = rf.predict(df_mod_real[feature_cols].values)

        fake_corr = int(preds_fake.sum())
        fake_n = len(preds_fake)
        real_corr = int((preds_real == 0).sum())
        real_n = len(preds_real)

        p_fake, f_low, f_high = wilson_score_interval(fake_corr, fake_n)
        p_real, r_low, r_high = wilson_score_interval(real_corr, real_n)
        bal_acc = 0.5 * (p_fake + p_real)

        logo_records.append({
            "generator": gen,
            "fake_detected": fake_corr,
            "fake_total": fake_n,
            "fake_recall": p_fake,
            "fake_ci": [round(f_low, 4), round(f_high, 4)],
            "real_acc": p_real,
            "real_ci": [round(r_low, 4), round(r_high, 4)],
            "balanced_acc": bal_acc
        })

    tot_fake_corr = sum(r["fake_detected"] for r in logo_records)
    tot_fake_n = sum(r["fake_total"] for r in logo_records)
    ov_pfake, ov_flow, ov_fhigh = wilson_score_interval(tot_fake_corr, tot_fake_n)
    mean_real = np.mean([r["real_acc"] for r in logo_records])
    mean_bal = np.mean([r["balanced_acc"] for r in logo_records])

    return {
        "per_generator": logo_records,
        "overall_fake_recall": ov_pfake,
        "overall_fake_ci": [round(ov_flow, 4), round(ov_fhigh, 4)],
        "overall_real_acc": mean_real,
        "mean_balanced_acc": mean_bal
    }

def main():
    if not os.path.exists(TRANSCODED_CSV):
        print(f"ERROR: {TRANSCODED_CSV} does not exist.")
        return

    df = pd.read_csv(TRANSCODED_CSV)
    print(f"Loaded {len(df)} transcoded clips from {TRANSCODED_CSV}.")

    all_feats = [c for c in df.columns if c.startswith(("aud_", "vid_", "txt_"))]
    av_feats = [c for c in df.columns if c.startswith(("aud_", "vid_"))]

    print(f"Feature set candidates: Audio+Video+Text ({len(all_feats)} feats) vs Audio+Video ({len(av_feats)} feats)")

    # --------------------------------------------------------------------------
    # 1. PRE-REGISTERED ABLATION STUDY
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 1: ABLATION STUDY (Audio+Video+Text vs Audio+Video Only)")
    print("Pre-registered rule: Keep text ONLY if it does not lower LOGO Balanced Accuracy")
    print("=" * 80)

    logo_all = evaluate_logo(df, all_feats)
    logo_av = evaluate_logo(df, av_feats)

    print(f"Audio + Video + Text (48 feats):")
    print(f"  LOGO Mean Balanced Acc: {logo_all['mean_balanced_acc']*100:.2f}%")
    print(f"  LOGO Unseen Fake Recall: {logo_all['overall_fake_recall']*100:.2f}% (95% CI: [{logo_all['overall_fake_ci'][0]*100:.1f}%, {logo_all['overall_fake_ci'][1]*100:.1f}%])")
    print(f"  LOGO Modern Real Acc:    {logo_all['overall_real_acc']*100:.2f}%\n")

    print(f"Audio + Video Only (40 feats):")
    print(f"  LOGO Mean Balanced Acc: {logo_av['mean_balanced_acc']*100:.2f}%")
    print(f"  LOGO Unseen Fake Recall: {logo_av['overall_fake_recall']*100:.2f}% (95% CI: [{logo_av['overall_fake_ci'][0]*100:.1f}%, {logo_av['overall_fake_ci'][1]*100:.1f}%])")
    print(f"  LOGO Modern Real Acc:    {logo_av['overall_real_acc']*100:.2f}%\n")

    # Apply decision rule
    if logo_all["mean_balanced_acc"] >= logo_av["mean_balanced_acc"]:
        selected_feats = all_feats
        selected_logo = logo_all
        ablation_verdict = f"Kept Audio+Video+Text ({len(all_feats)} feats): Balanced accuracy ({logo_all['mean_balanced_acc']*100:.2f}%) >= Audio+Video ({logo_av['mean_balanced_acc']*100:.2f}%)."
    else:
        selected_feats = av_feats
        selected_logo = logo_av
        ablation_verdict = f"Dropped Text -> Selected Audio+Video Only ({len(av_feats)} feats): Text reduced LOGO balanced accuracy from {logo_av['mean_balanced_acc']*100:.2f}% to {logo_all['mean_balanced_acc']*100:.2f}%."

    print(f"Ablation Decision: {ablation_verdict}")
    print(f"Final active feature count: {len(selected_feats)}")

    # --------------------------------------------------------------------------
    # 2. OUT-OF-FOLD THRESHOLD & ABSTAIN MARGIN CALIBRATION
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 2: OUT-OF-FOLD PROBABILITY & THRESHOLD OPTIMIZATION")
    print("=" * 80)

    X = df[selected_feats].values
    y = (df["label"] == "fake").astype(int).values

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf_oof = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    oof_probs = cross_val_predict(rf_oof, X, y, cv=cv, method="predict_proba")[:, 1]

    # Evaluate thresholds from 0.30 to 0.70 to maximize balanced accuracy
    threshold_candidates = np.arange(0.30, 0.71, 0.02)
    best_thresh = 0.50
    best_bal_acc = 0.0

    print(f"{'Threshold':<10s} | {'Balanced Acc':<14s} | {'Accuracy':<10s} | {'Fake Recall':<12s} | {'Real Recall':<12s}")
    print("-" * 65)
    for th in threshold_candidates:
        preds_th = (oof_probs >= th).astype(int)
        b_acc = balanced_accuracy_score(y, preds_th)
        acc = accuracy_score(y, preds_th)
        rec_f = recall_score(y, preds_th, pos_label=1)
        rec_r = recall_score(y, preds_th, pos_label=0)
        if b_acc > best_bal_acc:
            best_bal_acc = b_acc
            best_thresh = round(float(th), 2)
        if round(th, 2) in [0.40, 0.46, 0.48, 0.50, 0.52, 0.54, 0.60]:
            print(f"{th:<10.2f} | {b_acc*100:>12.2f}% | {acc*100:>8.2f}% | {rec_f*100:>10.2f}% | {rec_r*100:>10.2f}%")

    print(f"\nOptimal Decision Threshold: {best_thresh} (Max OOF Balanced Acc: {best_bal_acc*100:.2f}%)")

    # Abstain margin calibration: margin around threshold
    print("\n" + "=" * 80)
    print("STEP 3: ABSTAIN MARGIN CALIBRATION (Threshold = %.2f)" % best_thresh)
    print("=" * 80)
    print(f"{'Margin (+/-)':<14s} | {'Abstain Band':<16s} | {'Coverage':<12s} | {'Answered Acc':<14s} | {'Answered Bal Acc':<18s}")
    print("-" * 80)

    margins = [0.00, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]
    default_margin = 0.10
    margin_table = []

    for m in margins:
        lower_band = best_thresh - m
        upper_band = best_thresh + m
        answered_mask = (oof_probs < lower_band) | (oof_probs > upper_band)
        coverage = float(answered_mask.mean())
        if answered_mask.sum() > 0:
            y_ans = y[answered_mask]
            pred_ans = (oof_probs[answered_mask] >= best_thresh).astype(int)
            ans_acc = float(accuracy_score(y_ans, pred_ans))
            ans_bal = float(balanced_accuracy_score(y_ans, pred_ans))
        else:
            ans_acc, ans_bal = 0.0, 0.0

        band_str = f"[{lower_band:.2f}, {upper_band:.2f}]"
        print(f"{m:<14.2f} | {band_str:<16s} | {coverage*100:>10.1f}% | {ans_acc*100:>12.2f}% | {ans_bal*100:>16.2f}%")
        margin_table.append({
            "margin": m,
            "band": [round(lower_band, 3), round(upper_band, 3)],
            "coverage": round(coverage, 4),
            "answered_accuracy": round(ans_acc, 4),
            "answered_balanced_accuracy": round(ans_bal, 4)
        })

    # --------------------------------------------------------------------------
    # 3. TRAIN FINAL MODEL & GENERATE METADATA
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 4: FITTING FINAL MODEL & WRITING METADATA")
    print("=" * 80)

    final_model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    final_model.fit(X, y)

    # 5-Fold Stratified CV on all 170 clips with selected features
    cv_scores = cross_val_score(final_model, X, y, cv=cv, scoring="accuracy")
    cv_mean = float(cv_scores.mean())
    cv_std = float(cv_scores.std())
    print(f"5-Fold CV Accuracy on 170 clips: {cv_mean*100:.2f}% (+/- {cv_std*100:.2f}%)")

    # Feature importances
    feat_imps = sorted(zip(selected_feats, final_model.feature_importances_), key=lambda x: -x[1])
    top_10 = [{"feature": f, "importance": round(float(imp), 4)} for f, imp in feat_imps[:10]]

    # Clip counts
    clip_counts = {
        "total_clips": int(len(df)),
        "real_clips": int((df["label"] == "real").sum()),
        "fake_clips": int((df["label"] == "fake").sum()),
        "FakeAVCeleb_real": int(((df["corpus"] == "FakeAVCeleb") & (df["label"] == "real")).sum()),
        "FakeAVCeleb_fake": int(((df["corpus"] == "FakeAVCeleb") & (df["label"] == "fake")).sum()),
        "CelebVHQ_real": int(((df["corpus"] == "CelebV-HQ") & (df["label"] == "real")).sum()),
        "TalkingHeadBench_fake": int(((df["corpus"] == "TalkingHeadBench") & (df["label"] == "fake")).sum()),
    }

    metadata = {
        "model_version": "5.0-standardized-production",
        "training_date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "features": {
            "selected_feature_count": len(selected_feats),
            "feature_names": selected_feats,
            "ablation_decision": ablation_verdict,
            "top_features": top_10
        },
        "decision_policy": {
            "optimal_threshold": best_thresh,
            "abstain_margin": default_margin,
            "inconclusive_band": [round(best_thresh - default_margin, 3), round(best_thresh + default_margin, 3)],
            "margin_calibration_table": margin_table
        },
        "performance_benchmarks": {
            "five_fold_cv_accuracy": round(cv_mean, 4),
            "five_fold_cv_std": round(cv_std, 4),
            "leave_one_generator_out": {
                "mean_balanced_accuracy": round(selected_logo["mean_balanced_acc"], 4),
                "unseen_fake_recall": round(selected_logo["overall_fake_recall"], 4),
                "unseen_fake_recall_95_wilson_ci": selected_logo["overall_fake_ci"],
                "modern_real_accuracy": round(selected_logo["overall_real_acc"], 4),
                "per_generator_results": selected_logo["per_generator"]
            }
        },
        "training_distribution": clip_counts,
        "limitations": [
            "Evaluated on standardized 256x256 25fps talking heads; compressed or portrait videos must be normalized.",
            "Requires at least 30 tracked face frames and a clean speech audio track; silent or non-frontal clips are flagged as inconclusive.",
            "State-of-the-art diffusion avatars with photorealistic micro-kinematics (e.g. EmoPortrait, LivePortrait) exhibit lower detection recall than older neural talking heads.",
            "Text NLP features are sensitive to speaker dialect and prompt domain; probabilities near the decision threshold abstain as inconclusive."
        ]
    }

    # Save model and meta
    os.makedirs(os.path.dirname(FINAL_MODEL_PATH), exist_ok=True)
    joblib.dump(final_model, FINAL_MODEL_PATH)
    with open(FINAL_META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved final trained model to: {FINAL_MODEL_PATH}")
    print(f"Saved model metadata to:     {FINAL_META_PATH}")
    print("=" * 80)

if __name__ == "__main__":
    main()
