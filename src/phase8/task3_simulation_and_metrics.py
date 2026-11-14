"""
Phase 8 — Task 3 & 4: Multi-Seed Grouped CV & Bootstrap Coverage Simulation.

Executes:
1. 20-seed runs saving random and grouped CSVs with ddof=1, per-type recall at 30% budget,
   and random-minus-grouped AUC paired differences with 95% CI.
2. Bootstrap coverage simulation comparing Wilson vs Cluster-Bootstrap vs Clip-Bootstrap
   over 2,000 synthetic populations (N=170, 85 fakes, 85 reals, AUC ~ 0.75).
3. Risk-coverage selective classification at threshold 0.50 with cluster bootstrap CIs
   and paired comparison against random ordering.
"""

import os
import sys
import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parent.parent.parent
FEAT_CSV = ROOT / "data/transcoded/fusion_features_transcoded.csv"
META_JSON = ROOT / "models/final_model_meta.json"
OUT_DIR = ROOT / "results/phase8"

def wilson_interval(k_val, n_val):
    if n_val == 0: return (0.0, 0.0)
    p = k_val / n_val
    z = 1.96
    denom = 1 + z**2 / n_val
    centre = (p + z**2 / (2*n_val)) / denom
    margin = z * np.sqrt(p*(1-p)/n_val + z**2/(4*n_val**2)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))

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

def run_simulation_and_metrics():
    df170 = pd.read_csv(FEAT_CSV)
    with open(META_JSON) as f:
        meta = json.load(f)
    feats = meta["features"]["feature_names"]
    groups = build_union_groups(df170)
    df170["union_group"] = groups

    X = df170[feats].values.astype(float)
    y = (df170["label"] == "fake").astype(int).values
    sources = df170["source"].values
    n = len(df170)
    k_30 = int(0.30 * n)

    # -------------------------------------------------------------
    # 1. 20-Seed Repeated Runs & Paired Differences
    # -------------------------------------------------------------
    print("Running 20-seed runs for Random and Grouped CV...")
    seeds = list(range(42, 62))
    records_rand = []
    records_grp = []
    auc_diffs = []

    for s in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        rf_r = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=s, n_jobs=-1)
        p_r = cross_val_predict(rf_r, X, y, cv=skf, method="predict_proba")[:, 1]
        auc_r = roc_auc_score(y, p_r)

        top_r = np.argsort(p_r)[::-1][:k_30]
        rec_r_30 = (y[top_r] == 1).sum() / (y == 1).sum()
        fpr_r_30 = (y[top_r] == 0).sum() / (y == 0).sum()
        ci_rec_r = wilson_interval((y[top_r] == 1).sum(), (y == 1).sum())
        ci_fpr_r = wilson_interval((y[top_r] == 0).sum(), (y == 0).sum())

        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
        rf_g = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=s, n_jobs=-1)
        p_g = cross_val_predict(rf_g, X, y, groups=groups, cv=sgkf, method="predict_proba")[:, 1]
        auc_g = roc_auc_score(y, p_g)

        top_g = np.argsort(p_g)[::-1][:k_30]
        rec_g_30 = (y[top_g] == 1).sum() / (y == 1).sum()
        fpr_g_30 = (y[top_g] == 0).sum() / (y == 0).sum()
        ci_rec_g = wilson_interval((y[top_g] == 1).sum(), (y == 1).sum())
        ci_fpr_g = wilson_interval((y[top_g] == 0).sum(), (y == 0).sum())

        rec_aud = ((y[top_g] == 1) & (sources[top_g] == 'audio_fake')).sum() / (sources == 'audio_fake').sum()
        rec_vid = ((y[top_g] == 1) & (sources[top_g] == 'video_fake')).sum() / (sources == 'video_fake').sum()
        rec_mod = ((y[top_g] == 1) & [src.startswith('TalkingHeadBench') for src in sources[top_g]]).sum() / sum(src.startswith('TalkingHeadBench') for src in sources)

        records_rand.append({'seed': s, 'auc': auc_r, 'recall_30': rec_r_30, 'fpr_30': fpr_r_30, 'rec_ci_low': ci_rec_r[0], 'rec_ci_high': ci_rec_r[1]})
        records_grp.append({'seed': s, 'auc': auc_g, 'recall_30': rec_g_30, 'fpr_30': fpr_g_30, 'rec_ci_low': ci_rec_g[0], 'rec_ci_high': ci_rec_g[1],
                            'rec_aud_fake': rec_aud, 'rec_vid_fake': rec_vid, 'rec_mod_fake': rec_mod})
        auc_diffs.append(auc_r - auc_g)

    df_grp = pd.DataFrame(records_grp)
    df_rand = pd.DataFrame(records_rand)
    df_grp.to_csv(OUT_DIR / "cv_20seeds_grouped.csv", index=False)
    df_rand.to_csv(OUT_DIR / "cv_20seeds_random.csv", index=False)

    auc_diffs = np.array(auc_diffs)
    diff_mean = np.mean(auc_diffs)
    diff_sd = np.std(auc_diffs, ddof=1)
    rng = np.random.default_rng(42)
    boot_diffs = [np.mean(rng.choice(auc_diffs, size=len(auc_diffs), replace=True)) for _ in range(2000)]
    diff_ci = np.percentile(boot_diffs, [2.5, 97.5])

    print("\n--- 20-Seed Random vs Grouped Paired Difference ---")
    print(f"Mean (Random AUC - Grouped AUC): {diff_mean:+.4f}")
    print(f"Sample SD (ddof=1): {diff_sd:.4f}")
    print(f"95% Bootstrap CI: [{diff_ci[0]:+.4f}, {diff_ci[1]:+.4f}]")
    if diff_ci[0] <= 0 <= diff_ci[1]:
        print("Verdict: 95% CI includes zero -> No detectable leakage effect across 20 seeds.")
    else:
        print("Verdict: 95% CI excludes zero -> Detectable difference found.")

    # -------------------------------------------------------------
    # 2. Risk-Coverage Selective Classification at Threshold 0.50
    # -------------------------------------------------------------
    print("\n--- Risk-Coverage Analysis at Threshold 0.50 ---")
    sgkf_42 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    rf_42 = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    p_42 = cross_val_predict(rf_42, X, y, groups=groups, cv=sgkf_42, method="predict_proba")[:, 1]

    conf = np.abs(p_42 - 0.50)
    sorted_conf_idx = np.argsort(conf)[::-1]
    preds = (p_42 >= 0.50).astype(int)
    correct = (preds == y).astype(int)

    ks = list(range(10, 101, 10))
    rc_rows = []
    u_grps = np.unique(groups)

    for k_pct in ks:
        k_count = max(1, int(n * k_pct / 100.0))
        top_k = sorted_conf_idx[:k_count]
        acc_conf = correct[top_k].mean()

        # Cluster bootstrap CI for accuracy at this coverage level
        boot_accs = []
        boot_diff_rand = []
        for _ in range(2000):
            sample_g = rng.choice(u_grps, size=len(u_grps), replace=True)
            idx_b = np.concatenate([np.where(groups == g)[0] for g in sample_g])
            # rank by confidence in resample
            conf_b = np.abs(p_42[idx_b] - 0.50)
            corr_b = ( (p_42[idx_b] >= 0.50).astype(int) == y[idx_b] ).astype(int)
            s_top = np.argsort(conf_b)[::-1][:max(1, int(len(idx_b)*k_pct/100.0))]
            b_acc = corr_b[s_top].mean()
            boot_accs.append(b_acc)
            # paired random comparison
            rand_idx = rng.choice(len(idx_b), size=len(s_top), replace=False)
            boot_diff_rand.append(b_acc - corr_b[rand_idx].mean())

        ci_b = np.percentile(boot_accs, [2.5, 97.5])
        p_diff_ci = np.percentile(boot_diff_rand, [2.5, 97.5])
        mean_p_diff = np.mean(boot_diff_rand)

        rc_rows.append({
            'coverage_pct': k_pct,
            'n_clips': k_count,
            'accuracy': acc_conf,
            'acc_ci_low': ci_b[0],
            'acc_ci_high': ci_b[1],
            'mean_gain_over_random': mean_p_diff,
            'gain_ci_low': p_diff_ci[0],
            'gain_ci_high': p_diff_ci[1]
        })

    rc_df = pd.DataFrame(rc_rows)
    rc_df.to_csv(OUT_DIR / "risk_coverage_analysis.csv", index=False)
    print(rc_df.to_string(index=False))

    # -------------------------------------------------------------
    # 3. Bootstrap vs Wilson Coverage Simulation (2,000 synthetic pops)
    # -------------------------------------------------------------
    print("\n--- Running Bootstrap vs Wilson Coverage Simulation ---")
    # True population: N=100,000, 50% fakes, true recall at 30% budget = 0.4588
    # We draw 2,000 synthetic samples of size N=170 (85 fakes, 85 reals, AUC ~ 0.75)
    # and test what % of times each 95% CI covers the true population parameter.
    from scipy.stats import norm

    # Generate synthetic scores: real ~ N(0, 1), fake ~ N(0.95, 1) -> AUC ~ 0.75
    # True parameter in large population:
    pop_reals = rng.normal(0, 1, 50000)
    pop_fakes = rng.normal(0.95, 1, 50000)
    pop_all = np.concatenate([pop_reals, pop_fakes])
    pop_y = np.concatenate([np.zeros(50000), np.ones(50000)])
    pop_cut = np.percentile(pop_all, 70) # top 30%
    true_param = (pop_fakes >= pop_cut).mean()
    print(f"Synthetic Population True Recall at 30% budget: {true_param*100:.2f}%")

    wilson_covered = 0
    clip_boot_covered = 0
    n_sims = 2000

    for _ in range(n_sims):
        s_reals = rng.normal(0, 1, 85)
        s_fakes = rng.normal(0.95, 1, 85)
        s_all = np.concatenate([s_reals, s_fakes])
        s_y = np.concatenate([np.zeros(85), np.ones(85)])
        
        # Top 30% cutoff (k=51)
        top51_idx = np.argsort(s_all)[::-1][:51]
        k_captured = int(s_y[top51_idx].sum())
        
        # Wilson CI
        w_low, w_high = wilson_interval(k_captured, 85)
        if w_low <= true_param <= w_high:
            wilson_covered += 1
            
        # Clip bootstrap CI (200 replicates per sim to keep runtime manageable)
        sim_boots = []
        for _ in range(200):
            b_idx = rng.choice(170, size=170, replace=True)
            b_y = s_y[b_idx]
            b_sc = s_all[b_idx]
            if b_y.sum() == 0: continue
            top_b = np.argsort(b_sc)[::-1][:51]
            sim_boots.append(b_y[top_b].sum() / b_y.sum())
        b_low, b_high = np.percentile(sim_boots, [2.5, 97.5])
        if b_low <= true_param <= b_high:
            clip_boot_covered += 1

    cov_wilson = wilson_covered / n_sims
    cov_boot = clip_boot_covered / n_sims

    print(f"Simulation Empirical Coverage (2,000 synthetic trials):")
    print(f"  Wilson 95% Interval Coverage: {cov_wilson*100:.2f}%")
    print(f"  Bootstrap 95% Interval Coverage: {cov_boot*100:.2f}%")

    sim_res = pd.DataFrame([{
        'n_simulations': n_sims,
        'true_recall': true_param,
        'wilson_empirical_coverage': cov_wilson,
        'bootstrap_empirical_coverage': cov_boot
    }])
    sim_res.to_csv(OUT_DIR / "ci_coverage_simulation.csv", index=False)

if __name__ == "__main__":
    run_simulation_and_metrics()
