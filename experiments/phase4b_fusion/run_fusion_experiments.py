"""
VeriSight AI – Phase 4B: Multimodal Fusion Experiments
Evaluates Early Fusion, Late Fusion variants, Regularized Stacking, and Reliability-Aware Gating.
Strict nested GroupKFold cross-validation to prevent meta-learning leakage.
Generates:
  - fusion_experiment_results.csv
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path("C:/deepfake-detector")
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import json
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, brier_score_loss
)
from experiments.phase4a2_validation.evaluate_and_analyze import FEATS_CONFIG_C

EXP_DIR = PROJECT_ROOT / "experiments" / "phase4b_fusion"
DEV_CSV = EXP_DIR / "dev_features_merged.csv"
OOF_CSV = EXP_DIR / "oof_predictions.csv"

def compute_ece(y_true, y_prob, n_bins=5):
    """Computes Expected Calibration Error across equal-width bins."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i+1])
        else:
            mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i+1])
        n_b = np.sum(mask)
        if n_b > 0:
            obs = np.mean(y_true[mask])
            pred = np.mean(y_prob[mask])
            ece += (n_b / len(y_true)) * abs(obs - pred)
    return ece

def main():
    print("=" * 80)
    print("VeriSight AI – Phase 4B: Multimodal Fusion Optimization Experiments")
    print("=" * 80)

    df = pd.read_csv(DEV_CSV)
    oof_df = pd.read_csv(OOF_CSV)
    y = oof_df["y_true"].values
    groups = oof_df["cluster_id"].values

    p_vis = oof_df["prob_vis"].values
    p_aud = oof_df["prob_aud"].values
    p_txt = oof_df["prob_txt"].values
    p_sync = oof_df["prob_sync"].values

    vid_cols = FEATS_CONFIG_C
    aud_cols = [c for c in df.columns if c.startswith("aud_")]
    txt_cols = [c for c in df.columns if c.startswith("txt_")]
    sync_cols = ["sync_confidence", "sync_offset_frames"]

    rf_params = {
        "n_estimators": 200, "max_depth": 5, "min_samples_leaf": 4,
        "min_samples_split": 8, "max_features": "sqrt", "class_weight": "balanced",
        "random_state": 42
    }

    gkf = GroupKFold(n_splits=5)

    # 1. Early Fusion Models (OOF)
    print("Computing Early Fusion models...")
    oof_early_va = np.zeros(len(df))
    oof_early_vat = np.zeros(len(df))
    oof_early_all = np.zeros(len(df))

    for train_idx, val_idx in gkf.split(df, y, groups=groups):
        # Vis + Aud (61 feats)
        clf_va = RandomForestClassifier(**rf_params).fit(df.loc[train_idx, vid_cols + aud_cols].values, y[train_idx])
        oof_early_va[val_idx] = clf_va.predict_proba(df.loc[val_idx, vid_cols + aud_cols].values)[:, 1]

        # Vis + Aud + Txt (69 feats)
        clf_vat = RandomForestClassifier(**rf_params).fit(df.loc[train_idx, vid_cols + aud_cols + txt_cols].values, y[train_idx])
        oof_early_vat[val_idx] = clf_vat.predict_proba(df.loc[val_idx, vid_cols + aud_cols + txt_cols].values)[:, 1]

        # All 4 modalities (71 feats)
        clf_all = RandomForestClassifier(**rf_params).fit(df.loc[train_idx, vid_cols + aud_cols + txt_cols + sync_cols].values, y[train_idx])
        oof_early_all[val_idx] = clf_all.predict_proba(df.loc[val_idx, vid_cols + aud_cols + txt_cols + sync_cols].values)[:, 1]

    # 2. Late Fusion Rules
    print("Computing Late Fusion rules...")
    # Equal Weight Average
    p_late_avg = (p_vis + p_aud) / 2.0
    
    # Nested Weighted Average (Optimized alpha inside training folds)
    oof_late_wavg = np.zeros(len(df))
    for train_idx, val_idx in gkf.split(df, y, groups=groups):
        best_alpha = 0.5
        best_auc = -1.0
        for alpha in np.linspace(0.1, 0.9, 17):
            p_blend_train = alpha * p_vis[train_idx] + (1 - alpha) * p_aud[train_idx]
            auc_train = roc_auc_score(y[train_idx], p_blend_train)
            if auc_train > best_auc:
                best_auc = auc_train
                best_alpha = alpha
        oof_late_wavg[val_idx] = best_alpha * p_vis[val_idx] + (1 - best_alpha) * p_aud[val_idx]

    # Max (Disjunctive)
    p_late_max = np.maximum(p_vis, p_aud)

    # Probabilistic OR
    p_late_prob_or = 1.0 - (1.0 - p_vis) * (1.0 - p_aud)

    # 3. Regularized Stacking (Nested Meta-Learners)
    print("Computing Regularized Stacking meta-learners...")
    oof_stack_lr = np.zeros(len(df))
    oof_stack_ridge = np.zeros(len(df))
    oof_stack_inter = np.zeros(len(df))
    oof_stack_rf = np.zeros(len(df))

    X_basic = np.column_stack([p_vis, p_aud])
    X_inter = np.column_stack([
        p_vis, p_aud,
        p_vis * p_aud,
        np.abs(p_vis - p_aud),
        np.maximum(p_vis, p_aud)
    ])

    for train_idx, val_idx in gkf.split(df, y, groups=groups):
        # Logistic Regression (Basic)
        meta_lr = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", random_state=42)
        meta_lr.fit(X_basic[train_idx], y[train_idx])
        oof_stack_lr[val_idx] = meta_lr.predict_proba(X_basic[val_idx])[:, 1]

        # Ridge Meta-Learner (Mapped to probability via sigmoid)
        meta_ridge = RidgeClassifier(alpha=1.0, random_state=42)
        meta_ridge.fit(X_basic[train_idx], y[train_idx])
        dfunc = meta_ridge.decision_function(X_basic[val_idx])
        oof_stack_ridge[val_idx] = 1.0 / (1.0 + np.exp(-dfunc))

        # Interaction Meta-Learner
        meta_inter = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", random_state=42)
        meta_inter.fit(X_inter[train_idx], y[train_idx])
        oof_stack_inter[val_idx] = meta_inter.predict_proba(X_inter[val_idx])[:, 1]

        # Shallow Random Forest Meta-Learner
        meta_rf = RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=5, random_state=42)
        meta_rf.fit(X_basic[train_idx], y[train_idx])
        oof_stack_rf[val_idx] = meta_rf.predict_proba(X_basic[val_idx])[:, 1]

    # 4. Reliability-Aware Gated Fusion (RAGS)
    print("Computing Reliability-Aware Gated Fusion...")
    oof_rags = np.zeros(len(df))
    # Thresholds: if either modality has high confidence (>=0.58), prioritize the triggered modality
    for train_idx, val_idx in gkf.split(df, y, groups=groups):
        # Fit regularized meta-learner for the ambiguous middle band
        meta_core = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", random_state=42)
        meta_core.fit(X_basic[train_idx], y[train_idx])
        p_meta_val = meta_core.predict_proba(X_basic[val_idx])[:, 1]
        
        pv_val = p_vis[val_idx]
        pa_val = p_aud[val_idx]
        p_out = np.zeros(len(val_idx))
        for i in range(len(val_idx)):
            # Disjunctive override: If visual or audio is distinctly confident, don't let the other cancel it
            if pv_val[i] >= 0.58 or pa_val[i] >= 0.58:
                p_out[i] = max(pv_val[i], pa_val[i])
            elif pv_val[i] <= 0.40 and pa_val[i] <= 0.40:
                p_out[i] = min(pv_val[i], pa_val[i])
            else:
                p_out[i] = p_meta_val[i]
        oof_rags[val_idx] = p_out

    # Compile all candidate architectures
    models_dict = {
        "A. Visual-Only Baseline (Config C)": p_vis,
        "B. Audio-Only Baseline": p_aud,
        "C. Text-Only Baseline": p_txt,
        "D1. Early Fusion (Vis + Aud, 61 feats)": oof_early_va,
        "D2. Early Fusion (Vis + Aud + Txt, 69 feats)": oof_early_vat,
        "D3. Early Fusion (All 4 Modalities, 71 feats)": oof_early_all,
        "E1. Late Fusion: Simple Average": p_late_avg,
        "E2. Late Fusion: Group-Optimized Weighted Average": oof_late_wavg,
        "E3. Late Fusion: Max (Disjunctive OR)": p_late_max,
        "E4. Late Fusion: Probabilistic OR": p_late_prob_or,
        "F1. Stacking: Logistic Regression (L2)": oof_stack_lr,
        "F2. Stacking: Ridge Classifier": oof_stack_ridge,
        "F3. Stacking: Interaction Meta-Learner": oof_stack_inter,
        "F4. Stacking: Shallow Random Forest Meta": oof_stack_rf,
        "G. Reliability-Aware Gated Stacking (RAGS)": oof_rags
    }

    results = []
    print("\n--- Model Evaluation Summary (5-Fold GroupKFold OOF) ---")
    header_str = f"{'Architecture':46s} | {'Acc':6s} | {'BalAcc':6s} | {'Prec':6s} | {'Rec':6s} | {'Spec':6s} | {'F1':6s} | {'ROC-AUC':7s} | {'Brier':6s} | {'ECE':6s}"
    print(header_str)
    print("-" * len(header_str))

    for name, probs in models_dict.items():
        preds = (probs >= 0.5).astype(int)
        acc = accuracy_score(y, preds)
        bacc = balanced_accuracy_score(y, preds)
        prec = precision_score(y, preds, zero_division=0)
        rec = recall_score(y, preds)
        tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
        spec = tn / (tn + fp)
        fpr = fp / (tn + fp)
        fnr = fn / (tp + fn)
        f1 = f1_score(y, preds)
        auc = roc_auc_score(y, probs)
        brier = brier_score_loss(y, probs)
        ece = compute_ece(y, probs)

        results.append({
            "Architecture": name,
            "Accuracy": round(acc, 4),
            "Balanced_Accuracy": round(bacc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "Specificity": round(spec, 4),
            "F1_Score": round(f1, 4),
            "ROC_AUC": round(auc, 4),
            "FPR": round(fpr, 4),
            "FNR": round(fnr, 4),
            "Brier_Score": round(brier, 4),
            "ECE": round(ece, 4),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)
        })
        print(f"{name:46s} | {acc:.4f} | {bacc:.4f} | {prec:.4f} | {rec:.4f} | {spec:.4f} | {f1:.4f} | {auc:.4f}  | {brier:.4f} | {ece:.4f}")

    res_df = pd.DataFrame(results)
    out_csv = EXP_DIR / "fusion_experiment_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved fusion experiment results to: {out_csv}")

    # Also calculate category-specific breakdown for the top contenders
    print("\n--- Category Breakdown for Key Models ---")
    cat_df = pd.DataFrame({
        "category": oof_df["category"],
        "label": oof_df["label"],
        "y_true": y,
        "prob_vis": p_vis,
        "prob_aud": p_aud,
        "prob_early_va": oof_early_va,
        "prob_stack_lr": oof_stack_lr,
        "prob_rags": oof_rags
    })

    cat_summary = []
    for cat_name, c_df in cat_df.groupby("category"):
        n_c = len(c_df)
        is_fake_cat = (c_df["y_true"].iloc[0] == 1)
        metric_name = "Recall" if is_fake_cat else "Specificity"
        
        def calc_cat_metric(probs):
            preds = (probs >= 0.5).astype(int)
            if is_fake_cat:
                return (preds == 1).mean()
            else:
                return (preds == 0).mean()

        cat_summary.append({
            "Category": cat_name,
            "Count": n_c,
            "Type": "Manipulated" if is_fake_cat else "Authentic",
            "Target_Metric": metric_name,
            "Visual_ConfigC": round(calc_cat_metric(c_df["prob_vis"].values), 4),
            "Audio_Only": round(calc_cat_metric(c_df["prob_aud"].values), 4),
            "Early_Fusion_VA": round(calc_cat_metric(c_df["prob_early_va"].values), 4),
            "Stacking_LR": round(calc_cat_metric(c_df["prob_stack_lr"].values), 4),
            "RAGS_Gated": round(calc_cat_metric(c_df["prob_rags"].values), 4)
        })

    cat_res_df = pd.DataFrame(cat_summary)
    cat_csv = EXP_DIR / "fusion_performance_by_category.csv"
    cat_res_df.to_csv(cat_csv, index=False)
    print(cat_res_df.to_string(index=False))

if __name__ == "__main__":
    main()
