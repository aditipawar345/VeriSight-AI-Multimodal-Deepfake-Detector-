"""
compute_threshold_metrics.py
Day 6 Part A: Compute threshold metrics for frozen model at threshold 0.50.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score
from src.analysis.grouping import union_groups

ROOT = Path(__file__).resolve().parent
FEAT_CSV = ROOT / "data/transcoded/fusion_features_transcoded.csv"
OUT_CSV = ROOT / "results/final/threshold_metrics.csv"
OUT_MD = ROOT / "results/final/threshold_metrics_summary.md"

def main():
    df = pd.read_csv(FEAT_CSV)
    base_feats = [c for c in df.columns if c not in ["clip_id", "label", "corpus", "source"]]
    groups = union_groups(df["clip_id"].values, df["corpus"].values)
    y = (df["label"] == "fake").astype(int).values
    X = df[base_feats].values.astype(float)
    n = len(df)

    seeds = list(range(42, 62))
    records = []
    p_42 = None

    for s in seeds:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=s, n_jobs=-1)
        p = cross_val_predict(rf, X, y, groups=groups, cv=sgkf, method="predict_proba")[:, 1]
        if s == 42:
            p_42 = p

        pred_50 = (p >= 0.50).astype(int)
        tp = int(((pred_50 == 1) & (y == 1)).sum())
        fn = int(((pred_50 == 0) & (y == 1)).sum())
        fp = int(((pred_50 == 1) & (y == 0)).sum())
        tn = int(((pred_50 == 0) & (y == 0)).sum())

        rec_fake = tp / (tp + fn)
        fpr_real = fp / (fp + tn)
        bal_acc = (rec_fake + (1.0 - fpr_real)) / 2.0

        records.append({
            "seed": s,
            "recall_fake": rec_fake,
            "fpr_real": fpr_real,
            "balanced_accuracy": bal_acc,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "description": "out-of-fold estimate for the frozen model's behaviour on unseen speakers"
        })

    res_df = pd.DataFrame(records)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(OUT_CSV, index=False)
    print(f"Saved: {OUT_CSV}")

    # Seed 42 Cluster Bootstrap CI (2000 resamples)
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)
    group_to_indices = {g: np.where(groups == g)[0] for g in unique_groups}

    rng = np.random.default_rng(42)
    boot_rec, boot_fpr, boot_bacc = [], [], []

    for _ in range(2000):
        sample_g = rng.choice(unique_groups, size=n_groups, replace=True)
        idx_b = np.concatenate([group_to_indices[g] for g in sample_g])
        y_b = y[idx_b]
        p_b = p_42[idx_b]
        pred_b = (p_b >= 0.50).astype(int)

        tp_b = ((pred_b == 1) & (y_b == 1)).sum()
        fn_b = ((pred_b == 0) & (y_b == 1)).sum()
        fp_b = ((pred_b == 1) & (y_b == 0)).sum()
        tn_b = ((pred_b == 0) & (y_b == 0)).sum()

        if (tp_b + fn_b) > 0:
            rec_b = tp_b / (tp_b + fn_b)
            boot_rec.append(rec_b)
        if (fp_b + tn_b) > 0:
            fpr_b = fp_b / (fp_b + tn_b)
            boot_fpr.append(fpr_b)
        if (tp_b + fn_b) > 0 and (fp_b + tn_b) > 0:
            boot_bacc.append((rec_b + (1.0 - fpr_b)) / 2.0)

    ci_rec_42 = np.percentile(boot_rec, [2.5, 97.5])
    ci_fpr_42 = np.percentile(boot_fpr, [2.5, 97.5])
    ci_bacc_42 = np.percentile(boot_bacc, [2.5, 97.5])

    r42 = res_df[res_df["seed"] == 42].iloc[0]

    med_rec = res_df["recall_fake"].median()
    min_rec = res_df["recall_fake"].min()
    max_rec = res_df["recall_fake"].max()

    med_fpr = res_df["fpr_real"].median()
    min_fpr = res_df["fpr_real"].min()
    max_fpr = res_df["fpr_real"].max()

    med_bacc = res_df["balanced_accuracy"].median()
    min_bacc = res_df["balanced_accuracy"].min()
    max_bacc = res_df["balanced_accuracy"].max()

    summary_md = f"""# Threshold Metrics Summary (Frozen Model at Threshold 0.50)

**Evaluation note:** All metrics represent: *out-of-fold estimate for the frozen model's behaviour on unseen speakers*.  
**Dataset:** 170 clips across 146 union clusters  
**Cross-Validation:** 5-fold StratifiedGroupKFold across 20 random seeds (42 to 61)  
**Estimator:** RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=seed)  
**Decision Threshold:** Frozen at 0.50 (no threshold search)  

---

## Performance Summary Table

| Metric | Median across 20 seeds | Range across 20 seeds [Min, Max] | Seed 42 Value | Seed 42 95% Cluster-Bootstrap CI (2,000 resamples) |
|---|---|---|---|---|
| **Recall on Fakes (TPR)** | {med_rec*100:.2f}% | [{min_rec*100:.2f}%, {max_rec*100:.2f}%] | {r42['recall_fake']*100:.2f}% | [{ci_rec_42[0]*100:.2f}%, {ci_rec_42[1]*100:.2f}%] |
| **False-Positive Rate on Reals (FPR)** | {med_fpr*100:.2f}% | [{min_fpr*100:.2f}%, {max_fpr*100:.2f}%] | {r42['fpr_real']*100:.2f}% | [{ci_fpr_42[0]*100:.2f}%, {ci_fpr_42[1]*100:.2f}%] |
| **Balanced Accuracy** | {med_bacc*100:.2f}% | [{min_bacc*100:.2f}%, {max_bacc*100:.2f}%] | {r42['balanced_accuracy']*100:.2f}% | [{ci_bacc_42[0]*100:.2f}%, {ci_bacc_42[1]*100:.2f}%] |

All rows are documented with status **Provisional** in the presentation claims ledger.
"""

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(summary_md)

    print(f"Saved: {OUT_MD}")
    print("\n" + summary_md)

if __name__ == "__main__":
    main()
