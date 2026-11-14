"""
Phase 8 — Task 4 Control A: Second-Encode Sensitivity Script.

Extracts second-encode features for 30 real clips, predicts out-of-fold probabilities
under strict union grouping (146 clusters across 170 clips), computes paired difference,
cluster bootstrap CI, and standard deviation with explicit ddof=1.
"""

import os
import sys
import json
import csv
import tempfile
import numpy as np
import pandas as pd
from pathlib import Path
import re
from moviepy import VideoFileClip
import cv2
import librosa
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import whisper
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from src.config import FACE_LANDMARKER_PATH
from src.pipeline.preprocess import normalize_video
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
OUT_CSV = ROOT / "results/phase8/second_encode_sensitivity.csv"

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
    print("CONTROL A: SECOND-ENCODE SENSITIVITY UNDER UNION GROUPING")
    print("=" * 65)

    df_feat = pd.read_csv(FEAT_CSV)
    df_man = pd.read_csv(MAN_CSV).set_index("clip_id")
    with open(META_JSON) as f:
        meta = json.load(f)
    feat_names = meta["features"]["feature_names"]

    groups = build_union_groups(df_feat)
    df_feat['union_group'] = groups

    # 30 sampled real clips (20 FakeAVCeleb, 10 CelebV-HQ)
    real_df = df_feat[df_feat["label"] == "real"].copy()
    fav_sample = real_df[real_df["corpus"] == "FakeAVCeleb"]["clip_id"].sample(20, random_state=42).tolist()
    cv_sample = real_df[real_df["corpus"] == "CelebV-HQ"]["clip_id"].sample(10, random_state=42).tolist()
    sample_30 = fav_sample + cv_sample

    sample_groups = df_feat.set_index("clip_id").loc[sample_30, "union_group"]
    print(f"Sample of 30 clips spans {sample_groups.nunique()} unique union groups.")

    # Re-extract second encode features
    print("Extracting second-encode features...")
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

    temp_dir = tempfile.mkdtemp(prefix="second_encode_")
    double_feats_dict = {}

    try:
        for idx, cid in enumerate(sample_30):
            in_path = df_man.loc[cid, "transcoded_path"]
            norm2_path = os.path.join(temp_dir, f"norm2_{idx}.mp4")
            normalize_video(in_path, norm2_path)

            wav_path = os.path.join(temp_dir, f"aud_{idx}.wav")
            clip = VideoFileClip(norm2_path)
            clip.audio.write_audiofile(wav_path, logger=None)
            clip.close()
            aud_feats = extract_audio_features(wav_path)

            audio_arr = librosa.load(wav_path, sr=SR, mono=True)[0].astype(np.float32)
            res_w = whisper_model.transcribe(audio_arr, language="en", fp16=False)
            txt_feats = extract_text_features(res_w.get("text", "").strip())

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

            aud_names = [f"aud_{name}" for name in audio_feature_names()]
            vid_names = [f"vid_{name}" for name in VID_NAMES]
            txt_names = [f"txt_{name}" for name in TEXT_FEAT_NAMES]

            fmap = {}
            for k, v in zip(aud_names, aud_feats): fmap[k] = v
            for k, v in zip(vid_names, vid_feats): fmap[k] = v
            for k, v in zip(txt_names, txt_feats): fmap[k] = v

            vec = [fmap.get(fn, 0.0) for fn in feat_names]
            double_feats_dict[cid] = vec

            for p in [norm2_path, wav_path, tmp_vid_csv]:
                if os.path.exists(p): os.remove(p)

    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

    # Union-grouped 5-fold CV models
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    X_all = df_feat[feat_names].values.astype(float)
    y_all = (df_feat["label"] == "fake").astype(int).values

    paired_diffs = []
    p_single_list = []
    p_double_list = []
    clip_id_order = []

    for tr, te in sgkf.split(X_all, y_all, groups):
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
        rf.fit(X_all[tr], y_all[tr])
        
        te_cids = df_feat.iloc[te]["clip_id"].values
        for te_idx, cid in enumerate(te_cids):
            if cid in double_feats_dict:
                ps = rf.predict_proba([X_all[te[te_idx]]])[0, 1]
                pd_val = rf.predict_proba([double_feats_dict[cid]])[0, 1]
                p_single_list.append(ps)
                p_double_list.append(pd_val)
                paired_diffs.append(pd_val - ps)
                clip_id_order.append(cid)

    paired_diffs = np.array(paired_diffs)
    p_single_list = np.array(p_single_list)
    p_double_list = np.array(p_double_list)

    mean_diff = float(np.mean(paired_diffs))
    sd_diff = float(np.std(paired_diffs, ddof=1)) # sample standard deviation

    # Cluster bootstrap over the sample union groups (2000 replicates)
    sample_group_ids = df_feat.set_index("clip_id").loc[clip_id_order, "union_group"].values
    u_s_grps = np.unique(sample_group_ids)
    rng = np.random.default_rng(42)
    boot_diffs = []
    for _ in range(2000):
        resampled_g = rng.choice(u_s_grps, size=len(u_s_grps), replace=True)
        idx_b = np.concatenate([np.where(sample_group_ids == g)[0] for g in resampled_g])
        boot_diffs.append(np.mean(paired_diffs[idx_b]))

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    print(f"Second-encode Sensitivity (n=30 clips across {len(u_s_grps)} union clusters):")
    print(f"Mean Paired Difference (P_double - P_single): {mean_diff:+.4f}")
    print(f"SD of Differences (ddof=1): {sd_diff:.4f}")
    print(f"95% Cluster-Bootstrap CI: [{ci_low:+.4f}, {ci_high:+.4f}]")

    res_df = pd.DataFrame({
        "clip_id": clip_id_order,
        "union_group": sample_group_ids,
        "p_single": p_single_list,
        "p_double": p_double_list,
        "diff": paired_diffs
    })
    res_df.to_csv(OUT_CSV, index=False)
    print(f"Saved: {OUT_CSV}")

if __name__ == "__main__":
    main()
