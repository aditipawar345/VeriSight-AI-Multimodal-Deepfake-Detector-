"""
Evaluate Leave-One-Generator-Out (LOGO) on modern diffusion fakes (48 vs 50 features).
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

def parse_generator(clip_id: str) -> str:
    for gen in ["AniPortraitAudio", "AniPortraitVideo", "EmoPortrait", "Hallo2", "Hallo", "LivePortrait"]:
        if gen in clip_id:
            return gen
    return "Other"

def main():
    feat_df = pd.read_csv("data/transcoded/fusion_features_transcoded.csv")
    sync_df = pd.read_csv("results/phase8/syncnet_transcoded_170clips.csv")
    merged = pd.merge(feat_df, sync_df[["clip_id", "sync_confidence", "sync_offset_frames"]], on="clip_id")
    
    # Modern set: 25 fakes, 25 CelebV-HQ reals
    modern = merged[(merged["corpus"] == "TalkingHeadBench") | (merged["corpus"] == "CelebV-HQ")].copy()
    modern["generator"] = modern["clip_id"].apply(parse_generator)
    
    # Remove 'Other' clip as per DEV-002
    modern = modern[modern["generator"] != "Other"]
    
    generators = [g for g in modern["generator"].unique() if g != "Other"]
    print(f"Generators in LOGO: {generators}")
    
    feat_cols_48 = [c for c in feat_df.columns if c not in ["clip_id", "label", "corpus", "source"]]
    feat_cols_50 = feat_cols_48 + ["sync_confidence", "sync_offset_frames"]
    
    print("\n--- Modern Leave-One-Generator-Out (LOGO) Comparison ---")
    for name, cols in [("Baseline (48 features)", feat_cols_48), ("Augmented (+SyncNet, 50 features)", feat_cols_50)]:
        y_true_all = []
        preds_all = []
        
        for gen in generators:
            test_mask = (modern["generator"] == gen) | (modern["label"] == "real")
            train_pool = merged[~merged["clip_id"].isin(modern[modern["generator"] == gen]["clip_id"])]
            
            X_train = train_pool[cols].values
            y_train = (train_pool["label"] == "fake").astype(int).values
            
            X_test_gen = modern[modern["generator"] == gen][cols].values
            
            clf = RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=42)
            clf.fit(X_train, y_train)
            
            probs = clf.predict_proba(X_test_gen)[:, 1]
            y_true_all.extend([1] * len(probs))
            preds_all.extend(probs)
            
        recall = np.mean(np.array(preds_all) >= 0.50)
        print(f"{name}:")
        print(f"  Modern Fake Recall across generators (at 0.50): {recall * 100:.2f}% ({np.sum(np.array(preds_all) >= 0.50)}/{len(preds_all)})")

if __name__ == "__main__":
    main()
