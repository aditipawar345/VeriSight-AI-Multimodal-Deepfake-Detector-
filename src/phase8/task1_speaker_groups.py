"""
Phase 8 — Task 1: Speaker-Grouped Evaluation.

Extracts speaker IDs from clip filenames, builds connected components,
runs StratifiedGroupKFold 5-fold CV beside original random 5-fold CV,
and reports results to results/phase8/cv_random_vs_grouped.csv.
"""

import re
import os
import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import (balanced_accuracy_score, accuracy_score,
                              roc_auc_score, confusion_matrix)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent.parent
FEAT_CSV = ROOT / "data/transcoded/fusion_features_transcoded.csv"
META_JSON = ROOT / "models/final_model_meta.json"
OUT_DIR = ROOT / "results/phase8"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5

# ---------------------------------------------------------------------------
# 1. Load features and metadata
# ---------------------------------------------------------------------------
df = pd.read_csv(FEAT_CSV)
with open(META_JSON) as f:
    meta = json.load(f)

feat_names = meta["features"]["feature_names"]
X = df[feat_names].values.astype(float)
y_bin = (df["label"] == "fake").astype(int).values
y_source = df["source"].values
clip_ids = df["clip_id"].values

print(f"Dataset: {len(df)} clips, {X.shape[1]} features")
print(f"Label distribution: real={sum(y_bin==0)}, fake={sum(y_bin==1)}")

# ---------------------------------------------------------------------------
# 2. Speaker ID extraction & group formation
# ---------------------------------------------------------------------------
def extract_speakers(clip_id: str) -> frozenset:
    return frozenset(re.findall(r"id\d{5}", clip_id))

speaker_sets = [extract_speakers(c) for c in clip_ids]

# Build adjacency / connected components
n = len(clip_ids)
parent = list(range(n))

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(x, y):
    px, py = find(x), find(y)
    if px != py:
        parent[px] = py

# Build speaker-to-clip index
from collections import defaultdict
spk_to_clips = defaultdict(list)
for i, spk_set in enumerate(speaker_sets):
    for s in spk_set:
        spk_to_clips[s].append(i)

# Union clips sharing a speaker
for clips_sharing in spk_to_clips.values():
    for j in range(1, len(clips_sharing)):
        union(clips_sharing[0], clips_sharing[j])

groups_raw = np.array([find(i) for i in range(n)])

# Re-label components 0..K-1
group_map = {}
for g in groups_raw:
    if g not in group_map:
        group_map[g] = len(group_map)
groups = np.array([group_map[g] for g in groups_raw])

# Statistics
unique_groups, group_counts = np.unique(groups, return_counts=True)
n_groups = len(unique_groups)
max_group_size = group_counts.max()
max_group_pct = max_group_size / n

print(f"\nSpeaker groups: {n_groups} components")
print(f"Largest group: {max_group_size} clips ({max_group_pct*100:.1f}%)")
print(f"Singleton groups (clips with no speaker ID): {sum(speaker_sets[i] == frozenset() for i in range(n))}")

if max_group_pct > 0.30:
    print(f"\nWARNING: Largest group > 30% of clips. Checking if this is CelebV-HQ/TalkingHeadBench singletons...")
    # Singletons with no speaker ID: each is its own group (no overlap)
    # The large component likely comes from FakeAVCeleb source/target speaker sharing
    big_group_id = unique_groups[group_counts.argmax()]
    big_clips = [clip_ids[i] for i in range(n) if groups[i] == big_group_id]
    print(f"Large group clip examples: {big_clips[:5]}")
    print("Falling back to source-speaker only (first id token) for FakeAVCeleb")
    # Fallback: use only the SOURCE speaker (first token) as group
    def extract_source_speaker(clip_id):
        tokens = re.findall(r"id\d{5}", clip_id)
        return tokens[0] if tokens else f"singleton_{clip_id}"

    group_labels_str = np.array([extract_source_speaker(c) for c in clip_ids])
    group_map2 = {g: i for i, g in enumerate(sorted(set(group_labels_str)))}
    groups = np.array([group_map2[g] for g in group_labels_str])
    unique_groups, group_counts = np.unique(groups, return_counts=True)
    n_groups = len(unique_groups)
    max_group_size = group_counts.max()
    max_group_pct = max_group_size / n
    print(f"After source-speaker fallback: {n_groups} groups, largest = {max_group_size} ({max_group_pct*100:.1f}%)")

# Save group assignments
group_df = pd.DataFrame({"clip_id": clip_ids, "speaker_group": groups,
                          "n_speakers": [len(s) for s in speaker_sets]})
group_df.to_csv(OUT_DIR / "speaker_groups.csv", index=False)

# ---------------------------------------------------------------------------
# 3. RF configuration (same as Phase 7 final model)
# ---------------------------------------------------------------------------
def make_rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=SEED, n_jobs=-1)

# ---------------------------------------------------------------------------
# 4. Helper: Wilson 95% CI for a proportion
# ---------------------------------------------------------------------------
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2*n)) / denom
    margin = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))

# ---------------------------------------------------------------------------
# 5. Random 5-fold CV (reproduce Phase 7)
# ---------------------------------------------------------------------------
print("\n--- Random 5-fold CV (baseline reproduction) ---")
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
preds_random = cross_val_predict(make_rf(), X, y_bin, cv=skf, method="predict_proba")
p_fake_random = preds_random[:, 1]
y_pred_random = (p_fake_random >= 0.54).astype(int)

acc_random = accuracy_score(y_bin, y_pred_random)
bal_random = balanced_accuracy_score(y_bin, y_pred_random)
auc_random = roc_auc_score(y_bin, p_fake_random)
print(f"Accuracy: {acc_random*100:.2f}%  Balanced: {bal_random*100:.2f}%  AUC: {auc_random:.4f}")

# Per-fold stats
fold_rows_random = []
for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y_bin)):
    rf = make_rf()
    rf.fit(X[train_idx], y_bin[train_idx])
    pf = rf.predict_proba(X[test_idx])[:, 1]
    yp = (pf >= 0.54).astype(int)
    fold_rows_random.append({
        "method": "random_5fold",
        "fold": fold_idx,
        "accuracy": accuracy_score(y_bin[test_idx], yp),
        "balanced_accuracy": balanced_accuracy_score(y_bin[test_idx], yp),
        "auc": roc_auc_score(y_bin[test_idx], pf),
        "n_train": len(train_idx),
        "n_test": len(test_idx),
    })

# ---------------------------------------------------------------------------
# 6. Speaker-Grouped 5-fold CV
# ---------------------------------------------------------------------------
print("\n--- Speaker-Grouped 5-fold CV ---")
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
preds_grouped = cross_val_predict(make_rf(), X, y_bin, groups=groups,
                                   cv=sgkf, method="predict_proba")
p_fake_grouped = preds_grouped[:, 1]
y_pred_grouped = (p_fake_grouped >= 0.54).astype(int)

acc_grouped = accuracy_score(y_bin, y_pred_grouped)
bal_grouped = balanced_accuracy_score(y_bin, y_pred_grouped)
auc_grouped = roc_auc_score(y_bin, p_fake_grouped)
print(f"Accuracy: {acc_grouped*100:.2f}%  Balanced: {bal_grouped*100:.2f}%  AUC: {auc_grouped:.4f}")

fold_rows_grouped = []
for fold_idx, (train_idx, test_idx) in enumerate(sgkf.split(X, y_bin, groups)):
    rf = make_rf()
    rf.fit(X[train_idx], y_bin[train_idx])
    pf = rf.predict_proba(X[test_idx])[:, 1]
    yp = (pf >= 0.54).astype(int)
    fold_rows_grouped.append({
        "method": "grouped_5fold",
        "fold": fold_idx,
        "accuracy": accuracy_score(y_bin[test_idx], yp),
        "balanced_accuracy": balanced_accuracy_score(y_bin[test_idx], yp),
        "auc": roc_auc_score(y_bin[test_idx], pf) if len(set(y_bin[test_idx])) > 1 else float("nan"),
        "n_train": len(train_idx),
        "n_test": len(test_idx),
    })

# ---------------------------------------------------------------------------
# 7. Cluster bootstrap CI for grouped CV
# ---------------------------------------------------------------------------
print("\n--- Cluster bootstrap CI (2000 resamples, speaker groups) ---")
unique_grp_ids = np.unique(groups)
boot_bal = []
rng = np.random.default_rng(SEED)
for _ in range(2000):
    sampled_groups = rng.choice(unique_grp_ids, size=len(unique_grp_ids), replace=True)
    idx = np.concatenate([np.where(groups == g)[0] for g in sampled_groups])
    if len(set(y_bin[idx])) < 2:
        continue
    boot_bal.append(balanced_accuracy_score(y_bin[idx], y_pred_grouped[idx]))

ci_low, ci_high = np.percentile(boot_bal, [2.5, 97.5])
print(f"Grouped balanced accuracy: {bal_grouped*100:.2f}% (95% bootstrap CI: {ci_low*100:.2f}%–{ci_high*100:.2f}%)")

# ---------------------------------------------------------------------------
# 8. Per-type accuracy
# ---------------------------------------------------------------------------
print("\n--- Per-type accuracy (grouped CV predictions) ---")
type_rows = []
for source_type in sorted(set(y_source)):
    mask = y_source == source_type
    n_t = mask.sum()
    if n_t == 0:
        continue
    n_correct = (y_pred_grouped[mask] == y_bin[mask]).sum()
    ci = wilson_ci(n_correct, n_t)
    type_rows.append({
        "source": source_type,
        "n": n_t,
        "accuracy": n_correct / n_t,
        "ci_low": ci[0],
        "ci_high": ci[1],
    })
    print(f"  {source_type:40s} n={n_t:3d}  acc={n_correct/n_t*100:.1f}%  CI=[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]")

# ---------------------------------------------------------------------------
# 9. Speaker overlap between CelebV-HQ and TalkingHeadBench
# ---------------------------------------------------------------------------
celebvhq_spk = set()
thb_spk = set()
fav_spk = set()

for i, c in enumerate(clip_ids):
    corp = df.iloc[i]["corpus"] if "corpus" in df.columns else ""
    spk = speaker_sets[i]
    if "CelebV" in c or corp == "CelebV-HQ":
        celebvhq_spk |= spk
    elif "TalkingHead" in c or corp == "TalkingHeadBench":
        thb_spk |= spk
    else:
        fav_spk |= spk

print(f"\nCelebV-HQ speaker IDs found: {len(celebvhq_spk)} (expected 0 - no id\\d{{5}} in filenames)")
print(f"TalkingHeadBench speaker IDs found: {len(thb_spk)} (expected 0 - no id\\d{{5}} in filenames)")
print(f"FakeAVCeleb speaker IDs found: {len(fav_spk)}")
print("CelebV-HQ and TalkingHeadBench: speaker ID overlap CANNOT be checked (filenames lack id tokens)")
print("Note: Independence between CelebV-HQ reals and TalkingHeadBench fakes assumed but unverified.")

# ---------------------------------------------------------------------------
# 10. Save output CSV
# ---------------------------------------------------------------------------
all_rows = fold_rows_random + fold_rows_grouped
cv_df = pd.DataFrame(all_rows)
cv_df.to_csv(OUT_DIR / "cv_random_vs_grouped.csv", index=False)
print(f"\nSaved: {OUT_DIR / 'cv_random_vs_grouped.csv'}")

# Save type breakdown
type_df = pd.DataFrame(type_rows)
type_df.to_csv(OUT_DIR / "task1_per_type_accuracy.csv", index=False)

# Save summary stats
summary = {
    "n_clips": int(n),
    "n_speaker_groups": int(n_groups),
    "largest_group_size": int(max_group_size),
    "largest_group_pct": float(max_group_pct),
    "random_5fold_accuracy": float(acc_random),
    "random_5fold_balanced": float(bal_random),
    "random_5fold_auc": float(auc_random),
    "grouped_5fold_accuracy": float(acc_grouped),
    "grouped_5fold_balanced": float(bal_grouped),
    "grouped_5fold_auc": float(auc_grouped),
    "grouped_balanced_ci_low": float(ci_low),
    "grouped_balanced_ci_high": float(ci_high),
}
with open(OUT_DIR / "task1_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("Saved task1_summary.json")
print("\nDone — Task 1 complete.")
