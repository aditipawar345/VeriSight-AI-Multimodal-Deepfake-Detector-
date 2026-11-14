"""
reproduce_results.py
Day 3: Recompute headline numbers from saved inputs and check against claims_ledger.csv.
Uses src.analysis.grouping.union_groups and fixed seeds (42 to 61).
Writes results/final/reproduced_numbers.csv.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
from src.analysis.grouping import union_groups

ROOT = Path(__file__).resolve().parent
LEDGER_CSV = ROOT / "results/phase8/claims_ledger.csv"
OUT_CSV = ROOT / "results/final/reproduced_numbers.csv"
FEAT_CSV = ROOT / "data/transcoded/fusion_features_transcoded.csv"

def main():
    if not LEDGER_CSV.exists():
        print(f"Error: {LEDGER_CSV} not found.")
        sys.exit(1)

    ledger_df = pd.read_csv(LEDGER_CSV)

    # 1. Load 170-clip feature matrix & 48 baseline features
    df170 = pd.read_csv(FEAT_CSV)
    base_feats = [c for c in df170.columns if c not in ["clip_id", "label", "corpus", "source"]]
    
    # Canonical union groups from single implementation
    groups = union_groups(df170["clip_id"].values, df170["corpus"].values)
    df170["union_group"] = groups

    X = df170[base_feats].values.astype(float)
    y = (df170["label"] == "fake").astype(int).values
    sources = df170["source"].values
    n = len(df170)
    k_30 = int(0.30 * n)

    # 2. Recompute Task 3 20-seed runs (seeds 42 to 61)
    seeds = list(range(42, 62))
    records_rand = []
    records_grp = []
    auc_diffs = []
    for s in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        rf_r = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=s, n_jobs=-1)
        p_r = cross_val_predict(rf_r, X, y, cv=skf, method="predict_proba")[:, 1]
        auc_r = roc_auc_score(y, p_r)

        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
        rf_g = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=s, n_jobs=-1)
        p_g = cross_val_predict(rf_g, X, y, groups=groups, cv=sgkf, method="predict_proba")[:, 1]
        auc_g = roc_auc_score(y, p_g)

        top_g = np.argsort(p_g)[::-1][:k_30]
        rec_g_30 = (y[top_g] == 1).sum() / (y == 1).sum()
        fpr_g_30 = (y[top_g] == 0).sum() / (y == 0).sum()

        rec_aud = ((y[top_g] == 1) & (sources[top_g] == "audio_fake")).sum() / (sources == "audio_fake").sum()
        rec_vid = ((y[top_g] == 1) & (sources[top_g] == "video_fake")).sum() / (sources == "video_fake").sum()
        rec_mod = ((y[top_g] == 1) & [src.startswith("TalkingHeadBench") for src in sources[top_g]]).sum() / sum(src.startswith("TalkingHeadBench") for src in sources)

        prec_g_30 = (y[top_g] == 1).sum() / k_30

        records_grp.append({
            "seed": s, "auc": auc_g, "recall_30": rec_g_30, "fpr_30": fpr_g_30,
            "prec_30": prec_g_30, "rec_aud_fake": rec_aud, "rec_vid_fake": rec_vid, "rec_mod_fake": rec_mod
        })
        auc_diffs.append(auc_r - auc_g)

    df_task3_grp = pd.DataFrame(records_grp)

    # 3. Recompute Control B (nested selection, seed 42)
    sgkf_42 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    rf_base = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    p_base = cross_val_predict(rf_base, X, y, groups=groups, cv=sgkf_42, method="predict_proba")[:, 1]
    bal_base = balanced_accuracy_score(y, (p_base >= 0.50).astype(int))

    nested_baccs = []
    for tr, te in sgkf_42.split(X, y, groups):
        keep = []
        for fi in range(X.shape[1]):
            rauc = roc_auc_score(y[tr], X[tr, fi])
            if max(rauc, 1.0 - rauc) <= 0.70:
                keep.append(fi)
        rf_nest = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
        rf_nest.fit(X[tr][:, keep], y[tr])
        p_te = rf_nest.predict_proba(X[te][:, keep])[:, 1]
        nested_baccs.append(balanced_accuracy_score(y[te], (p_te >= 0.50).astype(int)))
    loss_control_b = (np.mean(nested_baccs) - bal_base) * 100.0

    # 4. Recompute Control C (provenance, seed 42)
    real_mask = (df170["label"] == "real")
    df_reals = df170[real_mask].copy()
    X_reals = df_reals[base_feats].values.astype(float)
    y_prov = (df_reals["corpus"] == "CelebV-HQ").astype(int).values
    groups_reals = union_groups(df_reals["clip_id"].values, df_reals["corpus"].values)
    sgkf_prov = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    rf_prov = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    p_prov = cross_val_predict(rf_prov, X_reals, y_prov, groups=groups_reals, cv=sgkf_prov, method="predict_proba")[:, 1]
    bal_acc_prov = balanced_accuracy_score(y_prov, (p_prov >= 0.50).astype(int))

    # 5. Recompute Control A (second-encode)
    second_encode_csv = ROOT / "results/phase8/second_encode_sensitivity.csv"
    if second_encode_csv.exists():
        df_sec = pd.read_csv(second_encode_csv)
        mean_diff_control_a = float(df_sec["diff"].mean())
    else:
        mean_diff_control_a = None

    # 6. Recompute Zero-Shot Modern Fake AUC (12/13 design, seed 42)
    df_clean = df170[~df170["source"].str.contains("additional_dataset", na=False)].copy()
    fav_df = df_clean[df_clean["corpus"] == "FakeAVCeleb"].copy()
    cv_df = df_clean[df_clean["corpus"] == "CelebV-HQ"].copy()
    thb_df = df_clean[df_clean["corpus"] == "TalkingHeadBench"].copy()

    rng_zs = np.random.default_rng(42)
    cv_indices = cv_df.index.values.copy()
    rng_zs.shuffle(cv_indices)
    train_cv_df = cv_df.loc[cv_indices[:12]]
    test_cv_df = cv_df.loc[cv_indices[12:]]

    train_zs = pd.concat([fav_df, train_cv_df], axis=0)
    test_zs = pd.concat([thb_df, test_cv_df], axis=0)
    rf_zs = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_zs.fit(train_zs[base_feats].values.astype(float), (train_zs["label"] == "fake").astype(int).values)
    p_zs = rf_zs.predict_proba(test_zs[base_feats].values.astype(float))[:, 1]
    auc_zs_1213 = roc_auc_score((test_zs["label"] == "fake").astype(int).values, p_zs)

    # Recomputed values dictionary
    recomputed_values = {
        "CLM-001": round(float(df_task3_grp[df_task3_grp["seed"] == 42]["auc"].values[0]), 4),
        "CLM-002": round(float(df_task3_grp["auc"].mean()), 4),
        "CLM-004": round(float(df_task3_grp["recall_30"].median()), 4),
        "CLM-005": round(float(df_task3_grp[df_task3_grp["seed"] == 42]["prec_30"].values[0]), 4),
        "CLM-006": round(float(df_task3_grp[df_task3_grp["seed"] == 42]["rec_aud_fake"].values[0]), 3),
        "CLM-007": round(float(df_task3_grp[df_task3_grp["seed"] == 42]["rec_vid_fake"].values[0]), 1),
        "CLM-008": round(float(df_task3_grp[df_task3_grp["seed"] == 42]["rec_mod_fake"].values[0]), 2),
        "CLM-009": round(float((df_task3_grp[df_task3_grp["seed"] == 42]["recall_30"].values[0] * 0.05) / 
                               (df_task3_grp[df_task3_grp["seed"] == 42]["recall_30"].values[0] * 0.05 + 
                                df_task3_grp[df_task3_grp["seed"] == 42]["fpr_30"].values[0] * 0.95)), 4),
        "CLM-010": round(mean_diff_control_a, 4) if mean_diff_control_a is not None else None,
        "CLM-011": round(float(bal_acc_prov), 2),
        "CLM-012": round(float(loss_control_b), 2),
        "CLM-013": round(float(np.mean(auc_diffs)), 3),
        "CLM-015": round(float(auc_zs_1213), 4),
    }

    results = []
    has_mismatch = False

    for _, row in ledger_df.iterrows():
        cid = str(row["claim_id"]).strip()
        if not cid or pd.isna(cid):
            continue
        
        ledger_val_str = str(row["value"]).strip()
        script = str(row["script"]).strip()
        status_col = str(row["status"]).strip()

        # If claim is in recomputed_values, compare
        if cid in recomputed_values and recomputed_values[cid] is not None:
            recomputed = recomputed_values[cid]
            try:
                ledger_val = float(ledger_val_str)
                abs_diff = abs(recomputed - ledger_val)
                if abs_diff <= 0.005:
                    status = "Match"
                else:
                    status = "Mismatch"
                    has_mismatch = True
                results.append({
                    "claim_id": cid,
                    "recomputed_value": recomputed,
                    "ledger_value": ledger_val,
                    "absolute_difference": round(abs_diff, 5),
                    "status": status
                })
            except ValueError:
                results.append({
                    "claim_id": cid,
                    "recomputed_value": recomputed,
                    "ledger_value": ledger_val_str,
                    "absolute_difference": "N/A",
                    "status": "Not reproducible"
                })
        else:
            # Row cannot be recomputed from existing script/inputs
            results.append({
                "claim_id": cid,
                "recomputed_value": "N/A",
                "ledger_value": ledger_val_str,
                "absolute_difference": "N/A",
                "status": "Not reproducible"
            })

    out_df = pd.DataFrame(results)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"Saved: {OUT_CSV}")
    print("\n--- REPRODUCTION RESULTS TABLE ---")
    print(out_df.to_string(index=False))

    counts = out_df["status"].value_counts().to_dict()
    print(f"\nSummary counts: Match={counts.get('Match', 0)}, Mismatch={counts.get('Mismatch', 0)}, Not reproducible={counts.get('Not reproducible', 0)}")

    if has_mismatch:
        print("\nERROR: Found Mismatch between recomputed value and claims ledger!")
        sys.exit(1)
    else:
        print("\nSuccess: All recomputed values matched ledger.")
        sys.exit(0)

if __name__ == "__main__":
    main()
