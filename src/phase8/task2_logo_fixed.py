"""
Phase 8 — Task 2: Fix the LOGO Leakage.

Addresses LOGO evaluation bias:
1. Splits modern reals (CelebV-HQ) into ~50/50 train and held-out test (12 train, 13 test) using seed 42.
2. In each LOGO fold:
   - Training set: FakeAVCeleb + all other TalkingHeadBench generators + training half of CelebV-HQ.
   - Test set: Fakes from the held-out generator + held-out test half of CelebV-HQ reals.
3. Drops the unidentifiable single 'additional_dataset' clip (logged in docs/deviations.md).
4. For each generator, reports fake recall, held-out real accuracy, and balanced accuracy with Wilson 95% CIs.
5. Saves results to results/phase8/logo_fixed.csv and updates limitations_status.md.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent.parent
FEAT_CSV = ROOT / "data/transcoded/fusion_features_transcoded.csv"
META_JSON = ROOT / "models/final_model_meta.json"
OUT_DIR = ROOT / "results/phase8"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

# Helper: Wilson 95% CI
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2*n)) / denom
    margin = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))

def run_fixed_logo():
    df = pd.read_csv(FEAT_CSV)
    with open(META_JSON) as f:
        meta = json.load(f)
    feat_names = meta["features"]["feature_names"]

    # Filter out 'additional_dataset' (1 clip)
    df_clean = df[~df["source"].str.contains("additional_dataset", na=False)].copy()
    print(f"Total clips after dropping unidentifiable additional_dataset clip: {len(df_clean)}")

    # Isolate partitions
    fav_df = df_clean[df_clean["corpus"] == "FakeAVCeleb"].copy()
    cv_df = df_clean[df_clean["corpus"] == "CelebV-HQ"].copy()
    thb_df = df_clean[df_clean["corpus"] == "TalkingHeadBench"].copy()

    # Split CelebV-HQ reals 50/50 (seed 42)
    rng = np.random.default_rng(SEED)
    cv_indices = cv_df.index.values.copy()
    rng.shuffle(cv_indices)

    n_cv = len(cv_indices)
    n_train_cv = n_cv // 2  # 12
    train_cv_idx = cv_indices[:n_train_cv]
    test_cv_idx = cv_indices[n_train_cv:]  # 13

    cv_train_df = cv_df.loc[train_cv_idx]
    cv_test_df = cv_df.loc[test_cv_idx]
    print(f"CelebV-HQ split: {len(cv_train_df)} train reals, {len(cv_test_df)} held-out test reals")

    # Generators to evaluate
    generators = sorted(thb_df["source"].unique())
    print(f"Generators to evaluate in LOGO: {generators}")

    results = []

    for gen in generators:
        gen_name = gen.replace("TalkingHeadBench (", "").replace(")", "")
        
        # Test set: fakes from current generator + held-out test reals
        test_fakes = thb_df[thb_df["source"] == gen]
        test_reals = cv_test_df
        test_df = pd.concat([test_fakes, test_reals], axis=0)

        # Train set: FakeAVCeleb + other THB generators + train reals
        other_fakes = thb_df[thb_df["source"] != gen]
        train_df = pd.concat([fav_df, other_fakes, cv_train_df], axis=0)

        X_train = train_df[feat_names].values.astype(float)
        y_train = (train_df["label"] == "fake").astype(int).values

        X_test = test_df[feat_names].values.astype(float)
        y_test = (test_df["label"] == "fake").astype(int).values

        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                    random_state=SEED, n_jobs=-1)
        rf.fit(X_train, y_train)

        # Inference on test set
        test_preds = (rf.predict_proba(X_test)[:, 1] >= 0.54).astype(int)

        n_fake = len(test_fakes)
        n_real = len(test_reals)

        fake_preds = test_preds[:n_fake]
        real_preds = test_preds[n_fake:]

        k_fake_det = int((fake_preds == 1).sum())
        k_real_corr = int((real_preds == 0).sum())

        fake_rec = k_fake_det / n_fake
        real_acc = k_real_corr / n_real
        bal_acc = (fake_rec + real_acc) / 2.0

        fake_ci = wilson_ci(k_fake_det, n_fake)
        real_ci = wilson_ci(k_real_corr, n_real)

        results.append({
            "generator": gen_name,
            "fake_total": n_fake,
            "fake_detected": k_fake_det,
            "fake_recall": round(fake_rec, 4),
            "fake_ci_low": round(fake_ci[0], 4),
            "fake_ci_high": round(fake_ci[1], 4),
            "held_out_real_total": n_real,
            "held_out_real_correct": k_real_corr,
            "held_out_real_acc": round(real_acc, 4),
            "real_ci_low": round(real_ci[0], 4),
            "real_ci_high": round(real_ci[1], 4),
            "balanced_accuracy": round(bal_acc, 4),
            "identity_status": "identity unverified"
        })

    # Summary row across all unseen generators
    tot_fake = sum(r["fake_total"] for r in results)
    tot_fake_det = sum(r["fake_detected"] for r in results)
    overall_fake_rec = tot_fake_det / tot_fake
    overall_fake_ci = wilson_ci(tot_fake_det, tot_fake)

    # Average real acc and balanced acc
    mean_real_acc = float(np.mean([r["held_out_real_acc"] for r in results]))
    mean_bal_acc = float(np.mean([r["balanced_accuracy"] for r in results]))

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "logo_fixed.csv", index=False)
    print(f"\nSaved results to {OUT_DIR / 'logo_fixed.csv'}")

    print("\n--- FIXED LOGO RESULTS ---")
    print(res_df.to_string(index=False))
    print(f"\nOverall Unseen Fake Recall: {overall_fake_rec*100:.2f}% [{overall_fake_ci[0]*100:.1f}%, {overall_fake_ci[1]*100:.1f}%]")
    print(f"Mean Held-Out Modern Real Accuracy: {mean_real_acc*100:.2f}% (Previously 100.0% inflated)")
    print(f"Mean Fixed LOGO Balanced Accuracy: {mean_bal_acc*100:.2f}%")

if __name__ == "__main__":
    run_fixed_logo()
