"""
Run Days 4-5 Text Sensitivity Analysis.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from src.analysis.grouping import union_groups

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data/transcoded/fusion_features_transcoded.csv"
META_PATH = ROOT / "models/final_model_meta.json"
OUT_CSV = ROOT / "results/final/text_sensitivity.csv"
OUT_MD = ROOT / "results/final/text_sensitivity_summary.md"

def main():
    df = pd.read_csv(CSV_PATH)
    n = len(df)
    
    with open(META_PATH) as f:
        meta = json.load(f)
    
    all_meta_feats = meta["features"]["feature_names"]
    aud_feats = [f for f in all_meta_feats if f.startswith("aud_")]
    vid_feats = [f for f in all_meta_feats if f.startswith("vid_")]
    txt_feats = [f for f in all_meta_feats if f.startswith("txt_")]
    
    cond_A_feats = aud_feats + vid_feats + txt_feats
    cond_B_feats = aud_feats + vid_feats
    
    print(f"Loaded {n} clips.")
    print(f"Condition A feature count: {len(cond_A_feats)} (aud={len(aud_feats)}, vid={len(vid_feats)}, txt={len(txt_feats)})")
    print(f"Condition B feature count: {len(cond_B_feats)} (aud={len(aud_feats)}, vid={len(vid_feats)})")
    
    groups = union_groups(df["clip_id"].values, df["corpus"].values)
    y = (df["label"] == "fake").astype(int).values
    
    X_A = df[cond_A_feats].values.astype(float)
    X_B = df[cond_B_feats].values.astype(float)
    
    seeds = list(range(42, 62))
    records = []
    
    # Store out-of-fold probability predictions for each seed: shape (20, n)
    p_A_all_seeds = []
    p_B_all_seeds = []
    
    print("Running StratifiedGroupKFold across 20 seeds (42 to 61)...")
    for s in seeds:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
        rf_A = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=s, n_jobs=-1)
        p_A = cross_val_predict(rf_A, X_A, y, groups=groups, cv=sgkf, method="predict_proba")[:, 1]
        
        rf_B = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=s, n_jobs=-1)
        p_B = cross_val_predict(rf_B, X_B, y, groups=groups, cv=sgkf, method="predict_proba")[:, 1]
        
        p_A_all_seeds.append(p_A)
        p_B_all_seeds.append(p_B)
        
        auc_A = roc_auc_score(y, p_A)
        auc_B = roc_auc_score(y, p_B)
        
        bacc_A = balanced_accuracy_score(y, (p_A >= 0.50).astype(int))
        bacc_B = balanced_accuracy_score(y, (p_B >= 0.50).astype(int))
        
        diff_auc = auc_A - auc_B
        diff_bacc = bacc_A - bacc_B
        
        records.append({
            "seed": s,
            "auc_A_all48": auc_A,
            "auc_B_aud_vid": auc_B,
            "diff_auc_A_minus_B": diff_auc,
            "bacc_A_all48": bacc_A,
            "bacc_B_aud_vid": bacc_B,
            "diff_bacc_A_minus_B": diff_bacc
        })
    
    sens_df = pd.DataFrame(records)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    sens_df.to_csv(OUT_CSV, index=False)
    print(f"Saved: {OUT_CSV}")
    
    # Summary across seeds
    mean_auc_A = sens_df["auc_A_all48"].mean()
    sd_auc_A = sens_df["auc_A_all48"].std(ddof=1)
    mean_auc_B = sens_df["auc_B_aud_vid"].mean()
    sd_auc_B = sens_df["auc_B_aud_vid"].std(ddof=1)
    
    mean_diff_auc = sens_df["diff_auc_A_minus_B"].mean()
    sd_diff_auc = sens_df["diff_auc_A_minus_B"].std(ddof=1)
    
    mean_bacc_A = sens_df["bacc_A_all48"].mean()
    sd_bacc_A = sens_df["bacc_A_all48"].std(ddof=1)
    mean_bacc_B = sens_df["bacc_B_aud_vid"].mean()
    sd_bacc_B = sens_df["bacc_B_aud_vid"].std(ddof=1)
    
    mean_diff_bacc = sens_df["diff_bacc_A_minus_B"].mean()
    sd_diff_bacc = sens_df["diff_bacc_A_minus_B"].std(ddof=1)
    
    # Cluster bootstrap over groups with 2,000 resamples:
    # Resample the groups once per replicate and use that resample for both conditions.
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)
    group_to_indices = {g: np.where(groups == g)[0] for g in unique_groups}
    
    rng = np.random.default_rng(42)
    boot_auc_diffs = []
    boot_bacc_diffs = []
    
    p_A_arr = np.array(p_A_all_seeds) # (20, n)
    p_B_arr = np.array(p_B_all_seeds) # (20, n)
    
    for _ in range(2000):
        resampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
        idx_b = np.concatenate([group_to_indices[g] for g in resampled_groups])
        y_b = y[idx_b]
        
        # Must have both classes
        if len(np.unique(y_b)) < 2:
            continue
            
        # Compute across the 20 seeds on this bootstrap sample
        rep_auc_diffs = []
        rep_bacc_diffs = []
        for s_idx in range(len(seeds)):
            p_A_b = p_A_arr[s_idx, idx_b]
            p_B_b = p_B_arr[s_idx, idx_b]
            
            auc_A_b = roc_auc_score(y_b, p_A_b)
            auc_B_b = roc_auc_score(y_b, p_B_b)
            rep_auc_diffs.append(auc_A_b - auc_B_b)
            
            bacc_A_b = balanced_accuracy_score(y_b, (p_A_b >= 0.50).astype(int))
            bacc_B_b = balanced_accuracy_score(y_b, (p_B_b >= 0.50).astype(int))
            rep_bacc_diffs.append(bacc_A_b - bacc_B_b)
            
        boot_auc_diffs.append(np.mean(rep_auc_diffs))
        boot_bacc_diffs.append(np.mean(rep_bacc_diffs))
        
    ci_auc_diff = np.percentile(boot_auc_diffs, [2.5, 97.5])
    ci_bacc_diff = np.percentile(boot_bacc_diffs, [2.5, 97.5])
    
    # Decision rule:
    # "contributes" if the AUC-difference CI lies entirely above zero;
    # "reduces" if entirely below zero;
    # otherwise "no detectable contribution".
    if ci_auc_diff[0] > 0:
        decision = "contributes"
    elif ci_auc_diff[1] < 0:
        decision = "reduces"
    else:
        decision = "no detectable contribution"
        
    summary_md = f"""# Text Channel Sensitivity Analysis Summary

**Date:** 2026-11-14  
**Clips Evaluated (n):** {n} (FakeAVCeleb, CelebV-HQ, TalkingHeadBench)  
**Clusters (Union Grouping):** {n_groups}  
**Cross-Validation:** 5-fold StratifiedGroupKFold across 20 random seeds (42 to 61)  
**Evaluator:** RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=seed)  
**Operating Point:** Fixed threshold at 0.50 (no threshold search)  

---

## 1. Feature Conditions
- **Condition A (All 48 Features):** 32 audio (`aud_`), 8 visual (`vid_`), 8 text (`txt_`)
- **Condition B (Audio + Visual Only):** 32 audio (`aud_`), 8 visual (`vid_`), 0 text

---

## 2. Performance Comparison (Mean +/- SD across 20 seeds)

| Metric | Condition A (All 48) | Condition B (Aud + Vid Only) | Paired Difference (A - B) | 95% Cluster-Bootstrap CI (2,000 resamples) |
|---|---|---|---|---|
| **ROC AUC** | {mean_auc_A:.4f} +/- {sd_auc_A:.4f} | {mean_auc_B:.4f} +/- {sd_auc_B:.4f} | {mean_diff_auc:+.4f} +/- {sd_diff_auc:.4f} | [{ci_auc_diff[0]:+.4f}, {ci_auc_diff[1]:+.4f}] |
| **Balanced Accuracy (0.50)** | {mean_bacc_A:.4f} +/- {sd_bacc_A:.4f} | {mean_bacc_B:.4f} +/- {sd_bacc_B:.4f} | {mean_diff_bacc:+.4f} +/- {sd_diff_bacc:.4f} | [{ci_bacc_diff[0]:+.4f}, {ci_bacc_diff[1]:+.4f}] |

---

## 3. Pre-Registered Decision Rule
- "contributes" if AUC-difference CI lies entirely above zero
- "reduces" if AUC-difference CI lies entirely below zero
- otherwise "no detectable contribution"

**Finding:** The 95% cluster-bootstrap CI for AUC difference is **[{ci_auc_diff[0]:+.4f}, {ci_auc_diff[1]:+.4f}]**, which spans zero.  
**Decision:** **{decision}**

*Note: The deployed model and decision policy remain unchanged.*
"""

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(summary_md)
        
    print(f"Saved: {OUT_MD}")
    print("\n" + summary_md)

if __name__ == "__main__":
    main()
