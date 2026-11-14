"""
Phase 8 — Task 4 Control B: Nested Feature Selection under Union Grouping.

Evaluates 48-feature baseline vs nested feature selection (features with training-fold
AUC > 0.70 dropped inside training folds only) under union grouping across 5 folds.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
FEAT_CSV = ROOT / "data/transcoded/fusion_features_transcoded.csv"
META_JSON = ROOT / "models/final_model_meta.json"
OUT_CSV = ROOT / "results/phase8/task4_control_b_nested_selection.csv"

def build_union_groups(df):
    import re
    def get_tokens(row):
        cid = row['clip_id']
        corp = row['corpus']
        tokens = set()
        fav_ids = re.findall(r'id\d{5}', cid)
        for fid in fav_ids: tokens.add('fav_' + fid)
        if corp == 'CelebV-HQ':
            tokens.add('celebvhq_' + cid.replace('ModernReal_CelebVHQ_', '').split('_')[0])
        elif corp == 'TalkingHeadBench':
            tokens.add('thb_' + (cid.split('--')[1].split('_')[0] if '--' in cid else cid))
        return tokens

    tokens_series = df.apply(get_tokens, axis=1)
    n = len(df)
    parent = list(range(n))
    def find(i):
        if parent[i] == i: return i
        parent[i] = find(parent[i])
        return parent[i]
    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj: parent[ri] = rj

    tok_map = {}
    for i, toks in enumerate(tokens_series):
        for t in toks:
            if t in tok_map: union(i, tok_map[t])
            else: tok_map[t] = i

    comp_map = {}
    groups = []
    for i in range(n):
        r = find(i)
        if r not in comp_map: comp_map[r] = len(comp_map)
        groups.append(comp_map[r])
    return np.array(groups)

def main():
    print("=" * 65)
    print("CONTROL B: NESTED FEATURE SELECTION UNDER UNION GROUPING")
    print("=" * 65)

    df = pd.read_csv(FEAT_CSV)
    with open(META_JSON) as f:
        meta = json.load(f)
    feats = meta["features"]["feature_names"]
    groups = build_union_groups(df)

    X = df[feats].values.astype(float)
    y = (df["label"] == "fake").astype(int).values

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    rf_base = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    p_base = cross_val_predict(rf_base, X, y, groups=groups, cv=sgkf, method="predict_proba")[:, 1]
    bal_base = balanced_accuracy_score(y, (p_base >= 0.50).astype(int))
    auc_base = roc_auc_score(y, p_base)

    nested_baccs = []
    features_dropped_per_fold = []

    for tr, te in sgkf.split(X, y, groups):
        keep = []
        dropped_count = 0
        for fi in range(X.shape[1]):
            rauc = roc_auc_score(y[tr], X[tr, fi])
            if max(rauc, 1.0 - rauc) <= 0.70:
                keep.append(fi)
            else:
                dropped_count += 1
        features_dropped_per_fold.append(dropped_count)
        
        rf_nest = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
        rf_nest.fit(X[tr][:, keep], y[tr])
        p_te = rf_nest.predict_proba(X[te][:, keep])[:, 1]
        nested_baccs.append(balanced_accuracy_score(y[te], (p_te >= 0.50).astype(int)))

    mean_nest_bal = np.mean(nested_baccs)
    sd_nest_bal = np.std(nested_baccs, ddof=1)
    loss = (mean_nest_bal - bal_base) * 100 # percentage points

    print(f"Full Model Baseline (48 feats): Balanced Accuracy = {bal_base*100:.2f}%, AUC = {auc_base:.4f}")
    print(f"Nested Feature Selection:       Balanced Accuracy = {mean_nest_bal*100:.2f}% +/- {sd_nest_bal*100:.2f}% (ddof=1)")
    print(f"Change (Loss):                 {loss:+.2f} percentage points")
    print(f"Mean features dropped per fold: {np.mean(features_dropped_per_fold):.1f}")

    res_df = pd.DataFrame([{
        "control": "nested_feature_selection",
        "baseline_bal_acc": bal_base,
        "nested_bal_acc": mean_nest_bal,
        "nested_bal_acc_sd": sd_nest_bal,
        "change_loss_pp": loss,
        "baseline_auc": auc_base
    }])
    res_df.to_csv(OUT_CSV, index=False)
    print(f"Saved: {OUT_CSV}")

if __name__ == "__main__":
    main()
