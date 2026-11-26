"""
Multimodal Media Assessment Inference Module.

Provides:
  - predict(video_path: str) -> dict
  - CLI: python -m src.pipeline.predict <video_path>

Execution Steps:
  1. Validate file (readable, non-empty)
  2. Normalize video via src.pipeline.preprocess.normalize_video (256x256, 25fps, H.264, 16kHz loudnorm)
  3. Extract Audio (32 features), Video (8 features, capped at 450 frames), and Text (8 features)
  4. Evaluate reliability checks:
     - Face tracking is below 50% of analysed frames
     - Speech is under 3 seconds
     - There is no audio track
     - Transcript is empty
  5. Compute label ('flagged' | 'not_flagged' | 'cannot_assess') and per-modality scores.
"""

import os
import sys
import time
import json
import tempfile
import argparse
from pathlib import Path

import cv2
import librosa
import numpy as np
import joblib
import whisper
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from moviepy import VideoFileClip

from src.config import (
    FINAL_MODEL_PATH, FINAL_META_PATH, FACE_LANDMARKER_PATH,
    AUDIO_MODEL_PATH, VIDEO_MODEL_PATH, TEXT_MODEL_PATH
)
from src.pipeline.preprocess import normalize_video
from src.video.extract_features import LIP_LANDMARK_INDICES, compute_mar
from src.video.train_classifier import build_feature_vector, FEATURE_NAMES
from src.video.face_tracker import RobustFaceTracker
from src.audit.extract_transcoded_features import (
    audio_feature_names, extract_audio_features, extract_text_features,
    TEXT_FEAT_NAMES, VIDEO_HEADER, MFCC_SR, SR, N_MFCC
)
try:
    from src.phase8.task5_syncnet import SyncNetFeatureExtractor
except Exception:
    SyncNetFeatureExtractor = None

# Global caches for loaded models
_FINAL_MODEL = None
_FINAL_META = None
_WHISPER_MODEL = None
_AUDIO_CLF = None
_VIDEO_CLF = None
_TEXT_CLF = None
_SYNCNET_EXTRACTOR = None

def get_loaded_models():
    global _FINAL_MODEL, _FINAL_META, _WHISPER_MODEL, _AUDIO_CLF, _VIDEO_CLF, _TEXT_CLF, _SYNCNET_EXTRACTOR
    if _FINAL_MODEL is None:
        if not os.path.exists(FINAL_MODEL_PATH):
            raise FileNotFoundError(f"Model file not found: {FINAL_MODEL_PATH}")
        _FINAL_MODEL = joblib.load(FINAL_MODEL_PATH)
    if _FINAL_META is None:
        if not os.path.exists(FINAL_META_PATH):
            raise FileNotFoundError(f"Metadata file not found: {FINAL_META_PATH}")
        with open(FINAL_META_PATH, "r", encoding="utf-8") as f:
            _FINAL_META = json.load(f)
    if _WHISPER_MODEL is None:
        _WHISPER_MODEL = whisper.load_model("base")
    if _AUDIO_CLF is None and os.path.exists(AUDIO_MODEL_PATH):
        try:
            _AUDIO_CLF = joblib.load(AUDIO_MODEL_PATH)
        except Exception:
            _AUDIO_CLF = None
    if _VIDEO_CLF is None and os.path.exists(VIDEO_MODEL_PATH):
        try:
            _VIDEO_CLF = joblib.load(VIDEO_MODEL_PATH)
        except Exception:
            _VIDEO_CLF = None
    if _TEXT_CLF is None and os.path.exists(TEXT_MODEL_PATH):
        try:
            _TEXT_CLF = joblib.load(TEXT_MODEL_PATH)
        except Exception:
            _TEXT_CLF = None
    if _SYNCNET_EXTRACTOR is None:
        try:
            _SYNCNET_EXTRACTOR = SyncNetFeatureExtractor()
        except Exception:
            _SYNCNET_EXTRACTOR = None
    return _FINAL_MODEL, _FINAL_META, _WHISPER_MODEL, _AUDIO_CLF, _VIDEO_CLF, _TEXT_CLF, _SYNCNET_EXTRACTOR

def build_landmarker():
    base = mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_PATH))
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=base,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.FaceLandmarker.create_from_options(opts)

def predict(video_path: str) -> dict:
    """
    Run full end-to-end media assessment on an MP4 video clip.
    Returns structured prediction dictionary with reliability audit, reasons, and per-modality scores.
    """
    start_total_time = time.time()
    timings = {}

    v_path = Path(video_path).resolve()
    if not v_path.exists():
        raise FileNotFoundError(f"File not found: {v_path}")
    if v_path.stat().st_size == 0:
        raise ValueError(f"File is empty: {v_path}")

    model, meta, whisper_model, audio_clf, video_clf, text_clf, syncnet_extractor = get_loaded_models()
    optimal_th = meta["decision_policy"]["optimal_threshold"]

    temp_dir = tempfile.mkdtemp(prefix="deepfake_inference_")
    try:
        # Step 1: Normalization
        t0 = time.time()
        norm_mp4 = os.path.join(temp_dir, "normalized.mp4")
        normalize_video(str(v_path), norm_mp4)
        timings["normalization_s"] = round(time.time() - t0, 3)

        # Step 2: Extract audio track
        t0 = time.time()
        wav_path = os.path.join(temp_dir, "audio.wav")
        has_audio = False
        try:
            clip = VideoFileClip(norm_mp4)
            duration_s = float(clip.duration) if clip.duration else 0.0
            if clip.audio is not None:
                clip.audio.write_audiofile(wav_path, logger=None)
                has_audio = os.path.exists(wav_path) and os.path.getsize(wav_path) > 1000
            clip.close()
        except Exception:
            duration_s = 0.0

        timings["audio_extraction_s"] = round(time.time() - t0, 3)

        # Audio features
        aud_feats = None
        has_speech = False
        if has_audio:
            aud_feats = extract_audio_features(wav_path)
            if aud_feats is not None:
                # check if audio is silence
                rms_mean = aud_feats[-2]
                if rms_mean > 0.001:
                    has_speech = True

        # Step 3: Video kinematics with RobustFaceTracker (automatic detection, multi-face tracking & intelligent coasting)
        t0 = time.time()
        vid_csv_path = os.path.join(temp_dir, "video_features.csv")
        tracker = RobustFaceTracker(
            model_path=str(FACE_LANDMARKER_PATH),
            max_faces=4,
            min_detection_confidence=0.25,
            max_coasting_gap=6,
            target_processing_dim=720
        )

        # Primary pass directly on the uploaded video (preserves native aspect ratio and high resolution)
        tracking_result = tracker.track_video(
            video_path=str(v_path),
            max_frames=450,
            output_csv_path=vid_csv_path
        )

        # Fallback to normalized mp4 only if native video decoding returned 0 frames
        if tracking_result.total_frames == 0 and os.path.exists(norm_mp4):
            tracking_result = tracker.track_video(
                video_path=str(norm_mp4),
                max_frames=450,
                output_csv_path=vid_csv_path
            )

        total_frames = tracking_result.total_frames
        frames_with_face = tracking_result.tracked_frames
        face_tracked_ratio = tracking_result.coverage
        timings["video_kinematics_s"] = tracking_result.timings_s.get("face_tracking_s", round(time.time() - t0, 3))

        vid_feats = build_feature_vector(vid_csv_path) if frames_with_face >= 10 else None

        # Step 4: Whisper transcription & NLP text features
        t0 = time.time()
        transcript_text = ""
        transcript_segments = []
        speech_duration_s = 0.0
        txt_feats = [0.0] * len(TEXT_FEAT_NAMES)
        if has_speech and has_audio:
            try:
                audio_arr = librosa.load(wav_path, sr=SR, mono=True)[0].astype(np.float32)
                res_w = whisper_model.transcribe(audio_arr, language="en", fp16=False)
                transcript_text = res_w.get("text", "").strip()
                segs = res_w.get("segments", [])
                if segs:
                    speech_duration_s = sum(float(s.get("end", 0.0)) - float(s.get("start", 0.0)) for s in segs)
                    transcript_segments = [
                        {
                            "start": round(float(s.get("start", 0.0)), 2),
                            "end": round(float(s.get("end", 0.0)), 2),
                            "text": s.get("text", "").strip()
                        }
                        for s in segs
                    ]
                else:
                    speech_duration_s = duration_s if transcript_text else 0.0
                if transcript_text:
                    txt_feats = extract_text_features(transcript_text)
            except Exception:
                transcript_text = ""
                transcript_segments = []
                speech_duration_s = 0.0
        timings["transcription_nlp_s"] = round(time.time() - t0, 3)

        # Reliability Audit
        reliability = {
            "face_tracked_ratio": round(face_tracked_ratio, 3),
            "frames_analyzed": total_frames,
            "frames_with_face": frames_with_face,
            "has_speech": has_speech,
            "speech_duration_s": round(speech_duration_s, 2),
            "duration_s": round(duration_s, 2),
            "primary_track_id": tracking_result.primary_track_id,
            "total_faces_detected": tracking_result.total_tracks_found,
            "tracking_diagnostics": {
                "coverage_pct": round(face_tracked_ratio * 100, 1),
                "is_tracking_valid": tracking_result.is_valid,
                "tracking_reasons": tracking_result.reasons,
            }
        }

        reasons = []
        is_reliable = True

        if not has_audio:
            is_reliable = False
            reasons.append("there is no audio track")

        if not has_speech:
            is_reliable = False
            reasons.append("no speech detected in audio")

        if not tracking_result.is_valid or face_tracked_ratio < 0.50:
            is_reliable = False
            if tracking_result.reasons:
                reasons.extend(tracking_result.reasons)
            else:
                reasons.append("face tracking is below 50% of analysed frames")

        if has_audio and speech_duration_s < 3.0:
            is_reliable = False
            reasons.append("speech is under 3 seconds")

        if not transcript_text or not transcript_text.strip():
            is_reliable = False
            reasons.append("transcript is empty")

        reliability["is_reliable"] = is_reliable

        # Prepare feature vector for model
        aud_names = [f"aud_{name}" for name in audio_feature_names()]
        vid_names = [f"vid_{name}" for name in FEATURE_NAMES]
        txt_names = [f"txt_{name}" for name in TEXT_FEAT_NAMES]

        feature_map = {}
        if aud_feats:
            for k, v in zip(aud_names, aud_feats):
                feature_map[k] = v
        else:
            for k in aud_names:
                feature_map[k] = 0.0

        if vid_feats:
            for k, v in zip(vid_names, vid_feats):
                feature_map[k] = v
        else:
            for k in vid_names:
                feature_map[k] = 0.0

        # SyncNet Audio-Visual Consistency
        t0 = time.time()
        sync_conf = 0.0
        sync_offset = 0
        if syncnet_extractor is not None and has_audio:
            try:
                sync_res = syncnet_extractor.extract_sync_features(str(norm_mp4))
                sync_conf = sync_res.get("sync_confidence", 0.0)
                sync_offset = sync_res.get("sync_offset_frames", 0)
            except Exception:
                sync_conf = 0.0
                sync_offset = 0
        timings["syncnet_av_s"] = round(time.time() - t0, 3)

        for k, v in zip(txt_names, txt_feats):
            feature_map[k] = v

        feature_map["sync_confidence"] = sync_conf
        feature_map["sync_offset_frames"] = sync_offset

        active_feature_order = meta["features"]["feature_names"]
        vector = [feature_map.get(fn, 0.0) for fn in active_feature_order]

        # Model Inference
        t0 = time.time()
        probs = model.predict_proba([vector])[0]
        p_fake = float(probs[1])
        timings["model_inference_s"] = round(time.time() - t0, 4)

        # Unimodal scores
        per_modality_scores = {}
        if audio_clf and aud_feats:
            try:
                per_modality_scores["audio_p_fake"] = round(float(audio_clf.predict_proba([aud_feats])[0][1]), 3)
            except Exception:
                per_modality_scores["audio_p_fake"] = None
        else:
            per_modality_scores["audio_p_fake"] = None

        if video_clf and vid_feats:
            try:
                per_modality_scores["video_p_fake"] = round(float(video_clf.predict_proba([vid_feats])[0][1]), 3)
            except Exception:
                per_modality_scores["video_p_fake"] = None
        else:
            per_modality_scores["video_p_fake"] = None

        if text_clf and txt_feats and any(x > 0 for x in txt_feats):
            try:
                per_modality_scores["text_p_fake"] = round(float(text_clf.predict_proba([txt_feats])[0][1]), 3)
            except Exception:
                per_modality_scores["text_p_fake"] = None
        else:
            per_modality_scores["text_p_fake"] = None

        # Determine label based on frozen threshold
        if is_reliable:
            final_p_fake = round(p_fake, 4)
            if p_fake >= optimal_th:
                verdict = "flagged"
                reasons.append(f"Score ({p_fake*100:.1f}%) is at or above the decision threshold ({optimal_th*100:.1f}%)")
            else:
                verdict = "not_flagged"
                reasons.append(f"Score ({p_fake*100:.1f}%) is below the decision threshold ({optimal_th*100:.1f}%)")
        else:
            verdict = "cannot_assess"
            final_p_fake = None  # Do not present an unvalidated score as a confirmed final assessment

        timings["total_pipeline_s"] = round(time.time() - start_total_time, 3)

        return {
            "verdict": verdict,
            "p_fake": final_p_fake,
            "raw_unvalidated_p_fake": round(p_fake, 4) if not is_reliable else None,
            "per_modality_scores": per_modality_scores,
            "reliability": reliability,
            "reasons": reasons,
            "transcript": transcript_text,
            "transcript_segments": transcript_segments,
            "features": feature_map,
            "feature_vector": vector,
            "timings_s": timings,
            "model_version": meta.get("model_version", "6.0-standardized"),
            "disclaimer": "This shows what the model used, not what is true about this video. Not checked: audio-visual sync, generator identity, image-only edits, footage without a visible speaking face."
        }

    finally:
        # Guarantee cleanup of temporary working directory
        if os.path.exists(temp_dir):
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)

def main():
    parser = argparse.ArgumentParser(description="Evaluate multimodal media status of an MP4 video clip")
    parser.add_argument("video_path", type=str, help="Path to input MP4 video file")
    args = parser.parse_args()

    res = predict(args.video_path)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
