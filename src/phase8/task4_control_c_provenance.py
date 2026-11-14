"""
Phase 8 — Task 4 Control C: Real-vs-Real Provenance Check Script.

Trains a Random Forest under union grouping to separate genuine FakeAVCeleb reals (n=60)
from genuine CelebV-HQ reals (n=25). Reports balanced accuracy vs 50% chance,
accuracy vs 70.59% majority baseline, AUC, and cluster counts.
"""

import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, accuracy_score

ROOT = Path(__file__).resolve().parent.parent.parent
FEAT_CSV = ROOT / "data/transcoded/fusion_features_transcoded.csv"
META_JSON = ROOT / "models/final_model_meta.json"
OUT_CSV = ROOT / "results/phase8/task4_control_c_provenance.csv"

def build_union_groups(df):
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
    print("CONTROL C: REAL-VS-REAL PROVENANCE UNDER UNION GROUPING")
    print("=" * 65)

    df_feat = pd.read_csv(FEAT_CSV)
    with open(META_JSON) as f:
        meta = json.load(f)
    feat_names = meta["features"]["feature_names"]

    # Filter to ground-truth real clips only (n=85)
    df_reals = df_feat[df_feat["label"] == "real"].copy().reset_index(drop=True)
    n_reals = len(df_reals)
    
    # 1. First-token grouping (historical)
    def get_first_token(cid):
        m = re.findall(r'id\d{5}', cid)
        return m[0] if m else f"singleton_{cid}"
    first_token_groups = pd.Series([get_first_token(cid) for cid in df_reals["clip_id"]]).astype("category").cat.codes.values
    n_groups_first_token = len(np.unique(first_token_groups))

    # 2. Strict union grouping
    union_groups = build_union_groups(df_reals)
    n_groups_union = len(np.unique(union_groups))

    print(f"Total genuine real clips: {n_reals} (FakeAVCeleb: {(df_reals['corpus']=='FakeAVCeleb').sum()}, CelebV-HQ: {(df_reals['corpus']=='CelebV-HQ').sum()})")
    print(f"Real-only group counts:")
    print(f"  First-token grouping: {n_groups_first_token} clusters")
    print(f"  Strict union grouping: {n_groups_union} clusters")

    X_reals = df_reals[feat_names].values.astype(float)
    y_prov = (df_reals["corpus"] == "CelebV-HQ").astype(int).values

    # Run 5-fold CV under union grouping
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    p_oof = cross_val_predict(rf, X_reals, y_prov, groups=union_groups, cv=sgkf, method="predict_proba")[:, 1]

    pred_50 = (p_oof >= 0.50).astype(int)
    bal_acc = balanced_accuracy_score(y_prov, pred_50)
    acc = accuracy_score(y_prov, pred_50)
    auc_val = roc_auc_score(y_prov, p_oof)
    maj_rate = max(sum(y_prov==0), sum(y_prov==1)) / n_reals

    print(f"\nUnion-Grouped Provenance Evaluation:")
    print(f"  Balanced Accuracy: {bal_acc*100:.2f}% (Chance baseline: 50.00%)")
    print(f"  Accuracy:          {acc*100:.2f}% (Majority class baseline: {maj_rate*100:.2f}%)")
    print(f"  ROC AUC:           {auc_val:.4f}")

    res_df = pd.DataFrame([{
        "control": "real_vs_real_provenance",
        "n_reals": n_reals,
        "n_clusters_first_token": n_groups_first_token,
        "n_clusters_union": n_groups_union,
        "balanced_accuracy": bal_acc,
        "chance_baseline": 0.50,
        "accuracy": acc,
        "majority_baseline": maj_rate,
        "roc_auc": auc_val
    }])
    res_df.to_csv(OUT_CSV, index=False)
    print(f"Saved: {OUT_CSV}")

if __name__ == "__main__":
    main()
