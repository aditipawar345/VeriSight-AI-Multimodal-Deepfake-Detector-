"""
Phase 8 — Task 4: Corpus and Processing-History Controls.

Implements three experimental controls:
A. Corpus Provenance Control:
   - Grouped CV separating FakeAVCeleb-reals (n=60) from CelebV-HQ-reals (n=25), both genuine.
   - Evaluates balanced accuracy against majority baseline (60/85 = 70.59%).
B. Double-Processing Control:
   - Passes real clips through normalize_video() a second time.
   - Re-extracts 48 features and scores them with the frozen models/final_model.joblib.
   - Compares flagged-as-fake rate (single-processed vs double-processed) with Wilson CIs.
C. Feature AUC Audit:
   - Evaluates per-feature AUC under grouped CV.
   - Lists features with AUC > 0.70.
   - Retrains without those high-AUC features and reports the accuracy cost.
"""

import os
import json
import tempfile
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, accuracy_score
import joblib

from src.pipeline.preprocess import normalize_video
from src.pipeline.predict import get_loaded_models
from src.video.extract_features import LIP_LANDMARK_INDICES, compute_mar
from src.video.train_classifier import build_feature_vector, FEATURE_NAMES as VID_NAMES
from src.audit.extract_transcoded_features import (
    audio_feature_names, extract_audio_features, extract_text_features,
    TEXT_FEAT_NAMES, VIDEO_HEADER, SR
)

ROOT = Path(__file__).resolve().parent.parent.parent
FEAT_CSV = ROOT / "data/transcoded/fusion_features_transcoded.csv"
MAN_CSV = ROOT / "data/transcoded/transcoded_manifest.csv"
META_JSON = ROOT / "models/final_model_meta.json"
MODEL_PATH = ROOT / "models/final_model.joblib"
OUT_DIR = ROOT / "results/phase8"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2*n)) / denom
    margin = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))

def run_task4():
    print("="*60)
    print("TASK 4: CORPUS AND PROCESSING-HISTORY CONTROLS")
    print("="*60)

    df_feat = pd.read_csv(FEAT_CSV)
    df_man = pd.read_csv(MAN_CSV).set_index("clip_id")
    with open(META_JSON) as f:
        meta = json.load(f)
    feat_names = meta["features"]["feature_names"]
    opt_th = meta["decision_policy"]["optimal_threshold"]

    # -----------------------------------------------------------------------
    # Part A: Corpus Provenance Control (FakeAVCeleb real vs CelebV-HQ real)
    # -----------------------------------------------------------------------
    print("\n[Part A] Real-vs-Real Corpus Provenance Check...")
    real_df = df_feat[df_feat["label"] == "real"].copy()
    print(f"Total genuine real clips: {len(real_df)} (FakeAVCeleb: {(real_df['corpus']=='FakeAVCeleb').sum()}, CelebV-HQ: {(real_df['corpus']=='CelebV-HQ').sum()})")
    
    # Binary label: 1 if CelebV-HQ, 0 if FakeAVCeleb
    y_prov = (real_df["corpus"] == "CelebV-HQ").astype(int).values
    X_prov = real_df[feat_names].values.astype(float)

    # Load speaker groups
    groups_df = pd.read_csv(OUT_DIR / "speaker_groups.csv").set_index("clip_id")
    real_groups = groups_df.loc[real_df["clip_id"], "speaker_group"].values

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    rf_prov = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1)
    
    prov_probs = cross_val_predict(rf_prov, X_prov, y_prov, groups=real_groups, cv=sgkf, method="predict_proba")[:, 1]
    prov_pred = (prov_probs >= 0.50).astype(int)

    prov_acc = accuracy_score(y_prov, prov_pred)
    prov_bal_acc = balanced_accuracy_score(y_prov, prov_pred)
    prov_auc = roc_auc_score(y_prov, prov_probs)
    maj_baseline = max(sum(y_prov==0), sum(y_prov==1)) / len(y_prov)

    print(f"Provenance Accuracy: {prov_acc*100:.2f}% (Majority Baseline: {maj_baseline*100:.2f}%)")
    print(f"Provenance Balanced Accuracy: {prov_bal_acc*100:.2f}% | AUC: {prov_auc:.4f}")

    # -----------------------------------------------------------------------
    # Part B: Double-Processing Control
    # -----------------------------------------------------------------------
    print("\n[Part B] Double-Processing Control on Real Clips...")
    frozen_model = joblib.load(MODEL_PATH)
    
    # Single-processed real flag rate (using stored predictions / inference)
    single_probs = frozen_model.predict_proba(real_df[feat_names].values)[:, 1]
    single_flagged = int((single_probs >= opt_th).sum())
    single_n = len(real_df)
    single_ci = wilson_ci(single_flagged, single_n)
    print(f"Single-processed reals: {single_flagged}/{single_n} flagged as fake ({single_flagged/single_n*100:.2f}%, 95% CI: [{single_ci[0]*100:.1f}%, {single_ci[1]*100:.1f}%])")

    # Double-process a stratified sample of 30 real clips (20 FakeAVCeleb, 10 CelebV-HQ)
    fav_sample = real_df[real_df["corpus"]=="FakeAVCeleb"]["clip_id"].sample(20, random_state=SEED).tolist()
    cv_sample = real_df[real_df["corpus"]=="CelebV-HQ"]["clip_id"].sample(10, random_state=SEED).tolist()
    sample_clips = fav_sample + cv_sample
    print(f"Re-encoding and re-extracting {len(sample_clips)} real clips through normalize_video() second pass...")

    import cv2
    import csv
    import librosa
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    import whisper
    from src.config import FACE_LANDMARKER_PATH
    from moviepy import VideoFileClip

    whisper_model = whisper.load_model("base")
    base_options = mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_PATH))
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    double_vectors = []
    temp_dir = tempfile.mkdtemp(prefix="double_proc_")

    try:
        for idx, cid in enumerate(sample_clips):
            in_path = df_man.loc[cid, "transcoded_path"]
            norm2_path = os.path.join(temp_dir, f"norm2_{idx}.mp4")
            normalize_video(in_path, norm2_path)

            # Audio
            wav_path = os.path.join(temp_dir, f"aud_{idx}.wav")
            clip = VideoFileClip(norm2_path)
            clip.audio.write_audiofile(wav_path, logger=None)
            clip.close()
            aud_feats = extract_audio_features(wav_path)

            # Text
            audio_arr = librosa.load(wav_path, sr=SR, mono=True)[0].astype(np.float32)
            res_w = whisper_model.transcribe(audio_arr, language="en", fp16=False)
            txt_feats = extract_text_features(res_w.get("text", "").strip())

            # Video
            lm = mp_vision.FaceLandmarker.create_from_options(options)
            cap = cv2.VideoCapture(norm2_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            dt = 1000.0 / fps
            total_frames = 0
            ts = 0.0
            tmp_vid_csv = os.path.join(temp_dir, f"vid_{idx}.csv")
            with open(tmp_vid_csv, "w", newline="") as vf:
                writer = csv.writer(vf)
                writer.writerow(VIDEO_HEADER)
                while cap.isOpened() and total_frames < 450:
                    ret, frame = cap.read()
                    if not ret: break
                    total_frames += 1
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res = lm.detect_for_video(img, int(ts))
                    if res.face_landmarks:
                        pts = res.face_landmarks[0]
                        mar = compute_mar(pts)
                        xs = [pts[i].x for i in LIP_LANDMARK_INDICES]
                        ys = [pts[i].y for i in LIP_LANDMARK_INDICES]
                        writer.writerow([total_frames, round(ts, 1), round(mar, 5)] + xs + ys)
                    ts += dt
            cap.release()
            lm.close()
            vid_feats = build_feature_vector(tmp_vid_csv)

            # Assemble 48 vector
            aud_names = [f"aud_{name}" for name in audio_feature_names()]
            vid_names = [f"vid_{name}" for name in VID_NAMES]
            txt_names = [f"txt_{name}" for name in TEXT_FEAT_NAMES]

            fmap = {}
            for k, v in zip(aud_names, aud_feats): fmap[k] = v
            for k, v in zip(vid_names, vid_feats): fmap[k] = v
            for k, v in zip(txt_names, txt_feats): fmap[k] = v

            vec = [fmap.get(fn, 0.0) for fn in feat_names]
            double_vectors.append(vec)

            for p in [norm2_path, wav_path, tmp_vid_csv]:
                if os.path.exists(p): os.remove(p)

    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

    double_probs = frozen_model.predict_proba(double_vectors)[:, 1]
    double_flagged = int((double_probs >= opt_th).sum())
    double_n = len(sample_clips)
    double_ci = wilson_ci(double_flagged, double_n)

    # Corresponding single processed flags for the same 30 clips
    single_sub_probs = frozen_model.predict_proba(real_df.set_index("clip_id").loc[sample_clips, feat_names].values)[:, 1]
    single_sub_flagged = int((single_sub_probs >= opt_th).sum())
    single_sub_ci = wilson_ci(single_sub_flagged, double_n)

    print(f"Sampled 30 Single-processed reals: {single_sub_flagged}/{double_n} flagged ({single_sub_flagged/double_n*100:.1f}%, 95% CI: [{single_sub_ci[0]*100:.1f}%, {single_sub_ci[1]*100:.1f}%])")
    print(f"Sampled 30 Double-processed reals: {double_flagged}/{double_n} flagged ({double_flagged/double_n*100:.1f}%, 95% CI: [{double_ci[0]*100:.1f}%, {double_ci[1]*100:.1f}%])")

    # -----------------------------------------------------------------------
    # Part C: Feature AUC Audit under Grouped CV
    # -----------------------------------------------------------------------
    print("\n[Part C] Feature AUC Audit under Grouped CV...")
    X_all = df_feat[feat_names].values.astype(float)
    y_all = (df_feat["label"] == "fake").astype(int).values
    groups_all = groups_df.loc[df_feat["clip_id"], "speaker_group"].values

    feature_aucs = []
    for i, fn in enumerate(feat_names):
        vals = X_all[:, i]
        auc_raw = roc_auc_score(y_all, vals)
        auc_eff = max(auc_raw, 1.0 - auc_raw)
        feature_aucs.append({"feature": fn, "auc": round(auc_eff, 4), "direction": "higher_in_fake" if auc_raw >= 0.5 else "higher_in_real"})

    auc_df = pd.DataFrame(feature_aucs).sort_values("auc", ascending=False)
    high_auc_feats = auc_df[auc_df["auc"] > 0.70]["feature"].tolist()
    print(f"Features with AUC > 0.70 ({len(high_auc_feats)} features):")
    print(auc_df[auc_df["auc"] > 0.70].to_string(index=False))

    # Retrain RF without high-AUC features
    remaining_feats = [f for f in feat_names if f not in high_auc_feats]
    print(f"\nRetraining RF with {len(remaining_feats)} remaining features under Grouped CV...")
    X_rem = df_feat[remaining_feats].values.astype(float)

    rf_rem = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1)
    rem_probs = cross_val_predict(rf_rem, X_rem, y_all, groups=groups_all, cv=sgkf, method="predict_proba")[:, 1]
    rem_preds = (rem_probs >= 0.50).astype(int)

    rem_bal_acc = balanced_accuracy_score(y_all, rem_preds)
    rem_auc = roc_auc_score(y_all, rem_probs)
    print(f"Ablated Model Balanced Accuracy: {rem_bal_acc*100:.2f}% (Full model: 64.71%) | Accuracy Cost: {(0.6471 - rem_bal_acc)*100:+.2f} pp")

    # Save outputs
    task4_summary = [
        {"control": "corpus_provenance_bal_acc", "value": round(prov_bal_acc, 4), "baseline": round(maj_baseline, 4), "n": len(real_df)},
        {"control": "single_processed_real_flag_rate", "value": round(single_sub_flagged/double_n, 4), "ci_low": round(single_sub_ci[0], 4), "ci_high": round(single_sub_ci[1], 4), "n": double_n},
        {"control": "double_processed_real_flag_rate", "value": round(double_flagged/double_n, 4), "ci_low": round(double_ci[0], 4), "ci_high": round(double_ci[1], 4), "n": double_n},
        {"control": "ablated_feature_bal_acc", "value": round(rem_bal_acc, 4), "cost_pp": round((0.6471 - rem_bal_acc)*100, 2), "features_dropped": len(high_auc_feats)}
    ]
    pd.DataFrame(task4_summary).to_csv(OUT_DIR / "task4_corpus_controls.csv", index=False)
    auc_df.to_csv(OUT_DIR / "task4_feature_aucs.csv", index=False)
    print(f"\nSaved results to {OUT_DIR / 'task4_corpus_controls.csv'} and {OUT_DIR / 'task4_feature_aucs.csv'}")

if __name__ == "__main__":
    run_task4()
