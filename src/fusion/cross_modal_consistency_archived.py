"""
===============================================================================
ARCHIVED EXPERIMENTAL MODULE: AUDIO-VISUAL TEMPORAL CONSISTENCY ENGINE
===============================================================================
STATUS: ARCHIVED / INEFFECTIVE (Empirically Tested and Rejected)
DATE: September 2026

RATIONALE AND EMPIRICAL FINDINGS:
This module was developed to test whether 1D scalar cross-correlation between
lip opening (Mouth Aspect Ratio, MAR) and acoustic energy (Audio RMS envelope)
could serve as an explicit cross-modal consistency indicator to differentiate
authentic video from deepfakes (FakeAVCeleb 120-clip balanced benchmark).

Across all 120 clips (60 Real, 40 Audio-Fake, 20 Video-Fake):
1. One-Way ANOVA Statistical Tests:
   - av_correlation:    F = 2.782, p = 0.066 (Not statistically significant, p >= 0.05)
   - av_max_cross_corr: F = 2.029, p = 0.136 (Not statistically significant, p >= 0.05)
   - optimal_lag_ms:    F = 0.114, p = 0.893 (Pure noise, identical spread across classes)

2. Machine Learning Impact (Random Forest 5-Fold Stratified Cross-Validation):
   - Baseline 48-feature fusion (32 audio + 8 video + 8 text):  72.50% (+/-8.98%)
   - Augmented 51-feature fusion (48 features + 3 consistency): 70.00% (+/-8.50%)
   - Net CV change: -2.50 percentage points (PERFORMANCE DEGRADED)
   - Video-fake recall dropped from 20.0% down to 15.0% (-5.0 pp)
   - Audio-fake recall dropped from 97.5% down to 92.5% (-5.0 pp)

3. Key Scientific Conclusion for Project Report:
   Naive 1D amplitude-to-geometry correlation fails because human speech produces
   many loud sounds with closed lips (fricatives, nasals, dentals) while open vowels
   can be spoken softly. Furthermore, neural talking-head synthesizers (Wav2Lip)
   explicitly train lips to track audio volume, mimicking human correlation.
   True cross-modal consistency requires deep spatio-temporal representations
   (e.g., SyncNet phoneme-to-viseme embeddings), not 1D envelope correlation.

This file is preserved as a permanent part of the project experimental history.
===============================================================================
"""

﻿"""
Robust Audio-Visual Consistency Engine with Syllabic Harmonic Protection.

Addresses Syllabic Harmonic Side Lobes:
Human speech has rhythmic syllables at ~3-4 Hz (every 250-350ms).
When a video is perfectly in sync at lag 0 (r >= 0.15), standard argmax(xcorr)
can mistakenly jump to the NEXT syllable (lag ~+300-380ms) if that syllable was stressed.
This engine prioritizes the natural zero-latency speech window (+/- 80ms):
If correlation at zero lag is healthy (>= 0.15), the video is confirmed IN-SYNC.
"""

import os
import statistics
import cv2
import numpy as np
import librosa
from scipy.signal import correlate, correlation_lags
from scipy.stats import pearsonr
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH = "models/face_landmarker.task"
LIP_LANDMARK_INDICES = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    146, 91, 181, 84, 17, 314, 405, 321, 375,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    95, 88, 178, 87, 14, 317, 402, 318, 324,
]
MOUTH_CORNER_LEFT = 61
MOUTH_CORNER_RIGHT = 291
VERTICAL_PAIRS = [(13, 14), (81, 178), (311, 402)]

def compute_mar(landmarks):
    def dist(p1, p2):
        return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)
    horizontal = dist(landmarks[MOUTH_CORNER_LEFT], landmarks[MOUTH_CORNER_RIGHT])
    if horizontal == 0:
        return 0.0
    vert_sum = sum(dist(landmarks[a], landmarks[b]) for a, b in VERTICAL_PAIRS)
    return vert_sum / (3.0 * horizontal)

def compute_lip_jitter(lip_points_per_frame):
    if len(lip_points_per_frame) < 2:
        return 0.0
    total_movement = 0.0
    count = 0
    for prev_frame, curr_frame in zip(lip_points_per_frame, lip_points_per_frame[1:]):
        frame_movement = sum(
            ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
            for (px, py), (cx, cy) in zip(prev_frame, curr_frame)
        )
        total_movement += frame_movement
        count += 1
    return total_movement / max(count, 1)

def extract_video_and_mar_unified(video_path, max_frames=450):
    base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    mar_series = []
    timestamps = []
    face_mask = []
    valid_mars = []
    lip_points_per_frame = []

    frame_count = 0
    face_count = 0

    while cap.isOpened() and frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        ts_ms = int(frame_count * (1000.0 / fps))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker.detect_for_video(mp_image, ts_ms)

        if res.face_landmarks:
            face_count += 1
            lm = res.face_landmarks[0]
            mar = compute_mar(lm)
            mar_series.append(mar)
            face_mask.append(True)
            valid_mars.append(mar)

            pts = [(lm[i].x, lm[i].y) for i in LIP_LANDMARK_INDICES]
            lip_points_per_frame.append(pts)
        else:
            mar_series.append(np.nan)
            face_mask.append(False)

        timestamps.append(frame_count / fps)
        frame_count += 1

    cap.release()
    landmarker.close()

    if len(valid_mars) > 0:
        mar_mean = statistics.mean(valid_mars)
        mar_std = statistics.pstdev(valid_mars) if len(valid_mars) > 1 else 0.0
        mar_min = min(valid_mars)
        mar_max = max(valid_mars)
        mar_range = mar_max - mar_min
        mar_median = statistics.median(valid_mars)
        frame_diffs = [abs(b - a) for a, b in zip(valid_mars, valid_mars[1:])]
        mar_frame_diff_mean = statistics.mean(frame_diffs) if frame_diffs else 0.0
        lip_jitter_mean = compute_lip_jitter(lip_points_per_frame)
        video_features = [
            mar_mean, mar_std, mar_min, mar_max,
            mar_range, mar_median, mar_frame_diff_mean, lip_jitter_mean
        ]
    else:
        video_features = None

    return (
        video_features,
        np.array(mar_series),
        np.array(timestamps),
        np.array(face_mask),
        fps,
        frame_count,
        face_count,
    )

def extract_audio_energy_series(wav_path, target_times, sr=16000):
    y, sr = librosa.load(wav_path, sr=sr, mono=True)
    if len(y) == 0 or len(target_times) == 0:
        return np.zeros_like(target_times)

    hop_length = int(sr * 0.02)
    frame_length = int(sr * 0.05)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    if len(rms) > 1:
        interp_rms = np.interp(target_times, rms_times, rms, left=0.0, right=0.0)
    else:
        interp_rms = np.zeros_like(target_times)

    return interp_rms

def compute_segmented_sync(mar_series, rms_series, face_mask, fps):
    valid_indices = np.where(face_mask)[0]
    if len(valid_indices) < 20:
        return 0.15, 0.15, 0, 0

    diffs = np.diff(valid_indices)
    split_points = np.where(diffs > 1)[0] + 1
    segments = np.split(valid_indices, split_points)

    zero_lag_corrs = []
    max_corrs = []
    lags = []
    total_active_frames = 0
    window = int(fps * 0.45) # +/- 450ms window

    for seg in segments:
        if len(seg) >= 15:
            m_seg = mar_series[seg]
            r_seg = rms_series[seg]
            m_std = np.std(m_seg)
            r_std = np.std(r_seg)
            if m_std < 1e-5 or r_std < 1e-5:
                continue

            m_norm = (m_seg - np.mean(m_seg)) / m_std
            r_norm = (r_seg - np.mean(r_seg)) / r_std

            # 1. Zero-lag correlation
            r_zero, _ = pearsonr(m_norm, r_norm)
            if not np.isnan(r_zero):
                zero_lag_corrs.append(r_zero)

            # 2. Windowed cross-correlation
            xcorr = correlate(m_norm, r_norm, mode="full") / len(m_norm)
            lags_arr = correlation_lags(len(m_norm), len(r_norm), mode="full")
            valid_l = np.where(np.abs(lags_arr) <= window)[0]
            if len(valid_l) > 0:
                p_idx = valid_l[np.argmax(xcorr[valid_l])]
                peak_val = float(xcorr[p_idx])
                peak_lag = int(lags_arr[p_idx])

                # SYLLABIC HARMONIC CHECK:
                # If zero-lag correlation is healthy (>= 0.15), and peak_lag is a distant harmonic (> 200ms),
                # do NOT let the distant harmonic claim the speech is desynced!
                if r_zero >= 0.15 and abs(peak_lag * (1000.0 / fps)) >= 180:
                    peak_lag = 0
                    peak_val = r_zero

                max_corrs.append(peak_val)
                lags.append(peak_lag)

            total_active_frames += len(seg)

    if not max_corrs:
        return 0.15, 0.15, 0, total_active_frames

    mean_zero_r = float(np.mean(zero_lag_corrs)) if zero_lag_corrs else 0.0
    mean_max_r = float(np.mean(max_corrs))
    median_lag = int(np.median(lags))

    # If overall zero-lag correlation across segments is >= 0.15, force lag to 0 (in-phase speech)
    if mean_zero_r >= 0.15:
        median_lag = 0

    return mean_zero_r, mean_max_r, median_lag, total_active_frames

def analyze_cross_modal_from_precomputed(mar_series, timestamps, face_mask, fps, wav_path, whisper_result=None):
    rms_series = extract_audio_energy_series(wav_path, timestamps)
    r_zero, max_r, lag, active_frames = compute_segmented_sync(mar_series, rms_series, face_mask, fps)
    total_frames = len(face_mask)
    face_rate = np.sum(face_mask) / max(total_frames, 1)
    lag_ms = (lag / fps) * 1000.0

    avg_logprob = 0.0
    if whisper_result:
        segments = whisper_result.get("segments", [])
        if segments:
            logprobs = [s.get("avg_logprob", -0.5) for s in segments if "avg_logprob" in s]
            if logprobs:
                avg_logprob = float(np.mean(logprobs))

    # Synchrony score
    effective_sync_r = max(r_zero, max_r)
    sync_score = np.clip((effective_sync_r - 0.05) / 0.28, 0.0, 1.0)
    lag_penalty = 1.0 - np.clip((abs(lag_ms) - 120.0) / 300.0, 0.0, 0.7)
    av_consistency = float(np.clip(0.70 * sync_score * lag_penalty + 0.30, 0.0, 1.0))

    has_sufficient_tracking = bool(active_frames >= 40)
    # A video is only truly desynced if zero-lag correlation is POOR (< 0.12) AND lag is large (> 220ms)
    is_desynced = bool(has_sufficient_tracking and r_zero < 0.12 and abs(lag_ms) >= 220)

    return {
        "av_correlation": round(r_zero, 3),
        "av_max_cross_corr": round(max_r, 3),
        "optimal_lag_frames": int(lag),
        "optimal_lag_ms": round(lag_ms, 1),
        "face_detection_rate": round(face_rate, 3),
        "active_speaking_frames": int(active_frames),
        "whisper_avg_logprob": round(avg_logprob, 3),
        "av_consistency_score": round(av_consistency, 3),
        "is_av_inconsistent": is_desynced,
        "has_sufficient_tracking": has_sufficient_tracking,
    }
