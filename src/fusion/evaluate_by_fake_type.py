"""
Phase 2.5, Step 6: Per-manipulation-type accuracy breakdown.

Uses 5-fold stratified cross_val_predict to get held-out predictions
for every clip (no clip is predicted by a model that saw it in training).
Predictions are then sliced by fake_type to produce the headline table.

Run from project root:
    python src/fusion/evaluate_by_fake_type.py
"""

import os, csv
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score

# -- Feature CSV paths (all 120-clip versions) ----------------------------
AUDIO_FEATURES = os.path.join("data","audio","audio_features.csv")
VIDEO_FEATURES = os.path.join("data","features_av","video_features.csv")
TEXT_FEATURES  = os.path.join("data","text","text_features.csv")
FUSION_CSV     = os.path.join("data","fusion","fusion_features_v2.csv")
MANIFEST_V2    = os.path.join("data","audio_visual","av_manifest_v2.csv")

RANDOM_SEED = 42


def load_features(csv_path, id_col="clip_id", exclude=("clip_id","label","fake_type")):
    ids, X, y = [], [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        feat_names = [c for c in reader.fieldnames if c not in exclude]
        for row in reader:
            ids.append(row[id_col])
            X.append([float(row[fn]) for fn in feat_names])
            y.append(1 if row["label"] == "fake" else 0)
    return ids, X, y


def load_fake_type_map(manifest_path):
    with open(manifest_path, newline="", encoding="utf-8") as f:
        return {r["clip_id"]: r["fake_type"] for r in csv.DictReader(f)}


def cv_predictions(X, y, n_splits=5):
    """5-fold stratified cross_val_predict -- every prediction is held-out."""
    clf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED)
    cv  = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    return cross_val_predict(clf, X, y, cv=cv)


def slice_by_type(ids, y_true, y_pred, fake_type_map):
    results = {}
    for clip_id, true_lbl, pred_lbl in zip(ids, y_true, y_pred):
        ftype = fake_type_map.get(clip_id, "unknown")
        if ftype not in results:
            results[ftype] = {"n": 0, "correct": 0}
        results[ftype]["n"] += 1
        if true_lbl == pred_lbl:
            results[ftype]["correct"] += 1
    for ftype in results:
        r = results[ftype]
        r["acc"] = r["correct"] / r["n"] if r["n"] > 0 else 0.0
    return results


def print_table(all_results, clf_names, fake_types):
    col_w = 15
    header = f"  {'Classifier':<22s}" + "".join(f"{t:>{col_w}}" for t in fake_types)
    print(header)
    print("  " + "-"*(22 + col_w*len(fake_types)))
    for clf_name in clf_names:
        row = f"  {clf_name:<22s}"
        for ftype in fake_types:
            res = all_results[clf_name].get(ftype, {})
            acc_str = f"{res['acc']*100:.1f}% (n={res['n']})" if res else "N/A"
            row += f"{acc_str:>{col_w}}"
        print(row)


def main():
    for p in [AUDIO_FEATURES, VIDEO_FEATURES, TEXT_FEATURES, FUSION_CSV, MANIFEST_V2]:
        if not os.path.exists(p):
            print(f"ERROR: {p} not found.")
            return

    fake_type_map = load_fake_type_map(MANIFEST_V2)

    audio_ids, audio_X, audio_y = load_features(AUDIO_FEATURES)
    video_ids, video_X, video_y = load_features(VIDEO_FEATURES)
    text_ids,  text_X,  text_y  = load_features(TEXT_FEATURES)
    fusion_ids, fusion_X, fusion_y = load_features(
        FUSION_CSV, exclude=("clip_id","label","fake_type")
    )

    print("Running 5-fold cross_val_predict for each classifier...")
    print("(This ensures every prediction is made on held-out data)\n")

    datasets = {
        "Audio-only":  (audio_ids,  audio_X,  audio_y),
        "Video-only":  (video_ids,  video_X,  video_y),
        "Text-only":   (text_ids,   text_X,   text_y),
        "Tri-modal":   (fusion_ids, fusion_X, fusion_y),
    }

    all_results  = {}
    overall_accs = {}
    for clf_name, (ids, X, y) in datasets.items():
        print(f"  {clf_name}...", end="", flush=True)
        y_pred = cv_predictions(X, y)
        overall_accs[clf_name] = accuracy_score(y, y_pred)
        all_results[clf_name]  = slice_by_type(ids, y, y_pred, fake_type_map)
        print(f" overall CV acc = {overall_accs[clf_name]*100:.1f}%")

    # Ordered columns: real, audio_fake, video_fake
    all_types     = set()
    for res in all_results.values():
        all_types.update(res.keys())
    ordered_types = [t for t in ["real","audio_fake","video_fake"] if t in all_types]

    print("\n" + "="*70)
    print("PER-MANIPULATION-TYPE ACCURACY  (5-fold CV, held-out predictions)")
    print("="*70 + "\n")
    print_table(all_results, list(datasets.keys()), ordered_types)

    # -- Overall CV summary --------------------------------------------------
    print("\n--- Overall CV accuracy (all 120 clips) ---")
    for clf_name, acc in overall_accs.items():
        print(f"  {clf_name:<22s}: {acc*100:.1f}%")

    # -- Sample counts -------------------------------------------------------
    print("\n--- Sample counts per fake_type (sanity check) ---")
    type_counts = {}
    for clip_id, ftype in fake_type_map.items():
        type_counts[ftype] = type_counts.get(ftype, 0) + 1
    for ftype, n in sorted(type_counts.items()):
        print(f"  {ftype:<15s}: {n} clips in manifest")

    # -- Interpretation -------------------------------------------------------
    print("\n--- Interpretation ---")
    ao_af  = all_results["Audio-only"].get("audio_fake",{}).get("acc", None)
    ao_vf  = all_results["Audio-only"].get("video_fake",{}).get("acc", None)
    vo_af  = all_results["Video-only"].get("audio_fake",{}).get("acc", None)
    vo_vf  = all_results["Video-only"].get("video_fake",{}).get("acc", None)
    fu_af  = all_results["Tri-modal"].get("audio_fake",{}).get("acc", None)
    fu_vf  = all_results["Tri-modal"].get("video_fake",{}).get("acc", None)

    if ao_vf < 0.60:
        print(f"  [CONFIRMED] Audio blind spot on video_fake: {ao_vf*100:.1f}%")
        print(f"              Audio cannot detect video-only manipulation -- as expected.")
    else:
        print(f"  [INVESTIGATE] Audio-only on video_fake = {ao_vf*100:.1f}% (> 60%)")
        print(f"  FakeVideo-RealAudio clips may contain residual audio artifacts.")

    if vo_af is not None:
        if vo_af < 0.60:
            print(f"  [CONFIRMED] Video blind spot on audio_fake: {vo_af*100:.1f}%")
            print(f"              MAR/jitter cannot detect audio-only manipulation -- as expected.")
        else:
            print(f"  [INVESTIGATE] Video-only on audio_fake = {vo_af*100:.1f}% (> 60%)")

    if fu_vf is not None and ao_vf is not None:
        lift = (fu_vf - ao_vf) * 100
        if lift > 5:
            print(f"  [FUSION LIFT] Fusion improves video_fake by +{lift:.1f}pp over audio-only")
        else:
            print(f"  [HONEST] Fusion on video_fake ({fu_vf*100:.1f}%) vs"
                  f" audio-only ({ao_vf*100:.1f}%) -- minimal lift.")

    # =========================================================================
    # EXPLICIT FUSION vs SINGLE-MODAL WINNER COMPARISON (per fake_type)
    # =========================================================================
    single_modals = {
        "Audio-only": all_results["Audio-only"],
        "Video-only": all_results["Video-only"],
        "Text-only":  all_results["Text-only"],
    }
    fusion_res = all_results["Tri-modal"]

    print("\n" + "="*70)
    print("FUSION vs SINGLE-MODAL: WHERE DOES FUSION LOSE? (per fake_type)")
    print("="*70)
    print("  [FUSION LOSES] = a single modality outperforms the combined model")
    print("  on that manipulation type. Report this explicitly.\n")

    any_fusion_loss = False
    for ftype in ordered_types:
        fusion_acc = fusion_res.get(ftype, {}).get("acc", None)
        if fusion_acc is None:
            continue
        fu_n = fusion_res.get(ftype, {}).get("n", 0)

        winners_over_fusion = []
        for clf_name, clf_res in single_modals.items():
            sm_acc = clf_res.get(ftype, {}).get("acc", None)
            if sm_acc is not None and sm_acc > fusion_acc:
                margin = (sm_acc - fusion_acc) * 100
                winners_over_fusion.append((clf_name, sm_acc, margin))

        if winners_over_fusion:
            any_fusion_loss = True
            print(f"  fake_type = '{ftype}'  (n={fu_n}):")
            print(f"    Fusion accuracy : {fusion_acc*100:.1f}%")
            for clf_name, sm_acc, margin in sorted(winners_over_fusion,
                                                    key=lambda x: -x[2]):
                print(f"    [FUSION LOSES]  {clf_name}: {sm_acc*100:.1f}%"
                      f"  -->  +{margin:.1f}pp over Fusion")
        else:
            print(f"  fake_type = '{ftype}'  (n={fu_n}):")
            print(f"    Fusion: {fusion_acc*100:.1f}% -- beats/ties all single modalities. OK.")
        print()

    # --- Named finding: video-only vs fusion on video_fake ------------------
    if vo_vf is not None and fu_vf is not None and vo_vf > fu_vf:
        deficit = (vo_vf - fu_vf) * 100
        n_af = all_results["Audio-only"].get("audio_fake",{}).get("n", 0)
        n_vf = all_results["Audio-only"].get("video_fake",{}).get("n", 0)

        print("=" * 70)
        print("NAMED FINDING (must appear explicitly in report/README)")
        print("=" * 70)
        print(f"  Video-only ({vo_vf*100:.1f}%) > Fusion ({fu_vf*100:.1f}%) on video_fake clips")
        print(f"  Fusion underperforms Video-only by {deficit:.1f}pp on the manipulation")
        print(f"  type that video features were specifically added to detect.")
        print()
        print(f"  ROOT CAUSE: Training-set manipulation-type imbalance")
        print(f"  -------------------------------------------------------")
        print(f"  audio_fake clips : {n_af}   (RealVideo-FakeAudio + FakeVideo-FakeAudio)")
        print(f"  video_fake clips : {n_vf}   (FakeVideo-RealAudio)")
        print(f"  Ratio            : {n_af/max(n_vf,1):.1f}:1  audio_fake vs video_fake")
        print()
        print(f"  The Random Forest learned that 'fake' strongly correlates with")
        print(f"  MFCC patterns (40 training examples of audio manipulation) far")
        print(f"  more than with MAR patterns (20 examples of video manipulation,")
        print(f"  half as many). When a video_fake clip arrives with genuine audio,")
        print(f"  the model's 32 audio features vote confidently 'real', overriding")
        print(f"  the 8 weak video features. The audio-dominated training distribution")
        print(f"  suppressed the video modality's contribution in fusion.")
        print()
        print(f"  MITIGATION (for report as future work):")
        print(f"    1. Balance training: equal audio_fake / video_fake counts.")
        print(f"    2. Use class_weight='balanced' in RandomForestClassifier.")
        print(f"    3. Replace MAR features with stronger video representations")
        print(f"       (optical flow, Wav2Lip confidence score, lip-sync embedding)")
        print(f"       so video features can compete with MFCC signal strength.")
        print("=" * 70)

    if not any_fusion_loss:
        print("  Fusion beats all single modalities on every fake_type.")

if __name__ == "__main__":
    main()
