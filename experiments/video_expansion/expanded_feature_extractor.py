"""
Experimental Expanded Video Feature Extractor (Phase 3).
Computes landmark dynamics, temporal motion, facial texture, and AV synchronization.
Completely isolated in experiments/video_expansion/.
"""

import math
import time
import os
import subprocess
import tempfile
import cv2
import numpy as np
import scipy.signal
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from pathlib import Path

# MediaPipe Landmarker Path
MODEL_PATH = Path("models/face_landmarker.task").resolve()

# Key Landmark Indices (MediaPipe Face Mesh 468/478 format)
# Lip
LIP_LANDMARK_INDICES = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    146, 91, 181, 84, 17, 314, 405, 321, 375,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    95, 88, 178, 87, 14, 317, 402, 318, 324,
]
MOUTH_CORNER_LEFT = 61
MOUTH_CORNER_RIGHT = 291
VERTICAL_PAIRS = [(13, 14), (81, 178), (311, 402)]

# Left Eye & Right Eye for EAR
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

# Eyebrows
LEFT_EYEBROW_INDICES = [70, 63, 105, 66, 107]
RIGHT_EYEBROW_INDICES = [300, 293, 334, 296, 336]

# Nose bridge / tip for rigid head center
NOSE_TIP = 1
NOSE_BRIDGE = 168

def _dist(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def compute_mar(landmarks):
    h = _dist(landmarks[MOUTH_CORNER_LEFT], landmarks[MOUTH_CORNER_RIGHT])
    if h <= 1e-6:
        return 0.0
    v = sum(_dist(landmarks[a], landmarks[b]) for a, b in VERTICAL_PAIRS)
    return float(v / (3.0 * h))

def compute_ear(landmarks, eye_indices):
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_indices]
    h = _dist(p1, p4)
    if h <= 1e-6:
        return 0.0
    v1 = _dist(p2, p6)
    v2 = _dist(p3, p5)
    return float((v1 + v2) / (2.0 * h))

def compute_eyebrow_elevation(landmarks, eyebrow_indices, eye_center):
    dists = [_dist(landmarks[i], eye_center) for i in eyebrow_indices]
    return float(np.mean(dists))

def extract_audio_rms(video_path: str, target_fps: float = 25.0, temp_dir: str = None) -> np.ndarray:
    """Extract synchronized audio Short-Time RMS energy envelope at target video frame rate."""
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_exe = "ffmpeg"

    wav_path = os.path.join(temp_dir or tempfile.gettempdir(), f"temp_sync_{os.getpid()}_{time.time_ns()}.wav")
    try:
        # Extract audio to 16kHz mono WAV
        cmd = [
            ffmpeg_exe, "-y", "-v", "quiet", "-i", video_path,
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            wav_path
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        if not os.path.exists(wav_path) or os.path.getsize(wav_path) < 100:
            return np.zeros(10)

        # Read samples
        import soundfile as sf
        audio_data, sr = sf.read(wav_path)
        if len(audio_data) == 0:
            return np.zeros(10)

        # Frame into windows matching target video FPS
        samples_per_frame = int(sr / target_fps)
        num_frames = int(len(audio_data) / samples_per_frame)
        if num_frames == 0:
            return np.zeros(10)

        rms_envelope = np.zeros(num_frames)
        for i in range(num_frames):
            frame_chunk = audio_data[i * samples_per_frame : (i + 1) * samples_per_frame]
            rms_envelope[i] = np.sqrt(np.mean(frame_chunk**2) + 1e-9)

        return rms_envelope
    except Exception:
        return np.zeros(10)
    finally:
        if os.path.exists(wav_path):
            try: os.remove(wav_path)
            except: pass

def extract_expanded_features(video_path: str, max_frames: int = 300) -> dict:
    """Extract 33 video features (A: 8 baseline + B: 9 dynamics + C: 6 motion + D: 6 texture + E: 4 AV-sync)."""
    t0 = time.time()
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    # Frame-level collectors
    mars = []
    lip_points_per_frame = []
    ears = []
    eyebrow_elev_l = []
    eyebrow_elev_r = []
    eyebrow_asym = []
    nose_positions = []
    
    # Motion & texture collectors
    prev_gray_face = None
    motion_mags = []
    mouth_motion_ratios = []
    motion_entropies = []
    frame_diffs = []
    texture_laps = []
    boundary_gradients = []
    color_sats = []

    frame_idx = 0
    timestamp_ms = 0.0
    frame_step_ms = 1000.0 / fps

    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h_img, w_img = frame.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = landmarker.detect_for_video(mp_image, int(timestamp_ms))
        timestamp_ms += frame_step_ms

        if result.face_landmarks:
            raw_lms = result.face_landmarks[0]
            # Convert normalized coords to pixel dict
            pts = {i: (raw_lms[i].x * w_img, raw_lms[i].y * h_img) for i in range(len(raw_lms))}

            # 1. MAR and lip points
            mar = compute_mar(pts)
            mars.append(mar)
            lip_pts = [pts[i] for i in LIP_LANDMARK_INDICES]
            lip_points_per_frame.append(lip_pts)

            # 2. EAR (eyes)
            ear_l = compute_ear(pts, LEFT_EYE_INDICES)
            ear_r = compute_ear(pts, RIGHT_EYE_INDICES)
            ear_mean = (ear_l + ear_r) / 2.0
            ears.append(ear_mean)

            # 3. Eyebrows
            eye_l_center = ((pts[33][0] + pts[133][0]) / 2.0, (pts[33][1] + pts[133][1]) / 2.0)
            eye_r_center = ((pts[362][0] + pts[263][0]) / 2.0, (pts[362][1] + pts[263][1]) / 2.0)
            elev_l = compute_eyebrow_elevation(pts, LEFT_EYEBROW_INDICES, eye_l_center)
            elev_r = compute_eyebrow_elevation(pts, RIGHT_EYEBROW_INDICES, eye_r_center)
            eyebrow_elev_l.append(elev_l)
            eyebrow_elev_r.append(elev_r)
            eyebrow_asym.append(abs(elev_l - elev_r))

            # 4. Nose position
            nose_positions.append(pts[NOSE_TIP])

            # 5. Face bounding box crop for motion & texture
            xs = [pts[i][0] for i in range(len(raw_lms))]
            ys = [pts[i][1] for i in range(len(raw_lms))]
            xmin, xmax = max(0, int(min(xs))), min(w_img - 1, int(max(xs)))
            ymin, ymax = max(0, int(min(ys))), min(h_img - 1, int(max(ys)))

            face_w = xmax - xmin
            face_h = ymax - ymin
            if face_w > 20 and face_h > 20:
                face_crop = frame[ymin:ymax, xmin:xmax]
                gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                resized_gray = cv2.resize(gray_face, (128, 128))

                # Texture: Laplacian variance
                lap_val = cv2.Laplacian(resized_gray, cv2.CV_64F).var()
                texture_laps.append(float(lap_val))

                # Boundary gradient contrast
                sobelx = cv2.Sobel(resized_gray, cv2.CV_64F, 1, 0, ksize=3)
                sobely = cv2.Sobel(resized_gray, cv2.CV_64F, 0, 1, ksize=3)
                grad_mag = np.sqrt(sobelx**2 + sobely**2)
                # Outer perimeter (10px border) vs inner face center
                perimeter_mask = np.zeros((128, 128), dtype=bool)
                perimeter_mask[:10, :] = True
                perimeter_mask[-10:, :] = True
                perimeter_mask[:, :10] = True
                perimeter_mask[:, -10:] = True
                inner_mask = ~perimeter_mask
                mean_perim = np.mean(grad_mag[perimeter_mask])
                mean_inner = np.mean(grad_mag[inner_mask]) + 1e-6
                boundary_gradients.append(float(mean_perim / mean_inner))

                # Color saturation (HSV)
                hsv_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
                sat_mean = np.mean(hsv_face[:, :, 1]) / 255.0
                color_sats.append(float(sat_mean))

                # Optical flow (Farneback on normalized 128x128 face)
                if prev_gray_face is not None:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray_face, resized_gray, None,
                        pyr_scale=0.5, levels=2, winsize=13,
                        iterations=2, poly_n=5, poly_sigma=1.1, flags=0
                    )
                    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                    motion_mags.append(float(np.mean(mag)))

                    # Mouth motion ratio (lower 40% of face relative to total)
                    mouth_mag = np.mean(mag[76:, :])
                    whole_mag = np.mean(mag) + 1e-6
                    mouth_motion_ratios.append(float(mouth_mag / whole_mag))

                    # Angle entropy (direction distribution)
                    hist, _ = np.histogram(ang, bins=8, range=(0, 2*np.pi))
                    hist = hist / (np.sum(hist) + 1e-9)
                    entropy = -sum(p * np.log2(p + 1e-9) for p in hist)
                    motion_entropies.append(float(entropy))

                    # Frame diff
                    diff = np.mean(np.abs(resized_gray.astype(float) - prev_gray_face.astype(float)))
                    frame_diffs.append(float(diff))

                prev_gray_face = resized_gray

    cap.release()
    landmarker.close()

    # --- Group A: 8 Baseline MAR Features ---
    if len(mars) == 0:
        return None  # No face tracked
    
    mar_mean = float(np.mean(mars))
    mar_std = float(np.std(mars))
    mar_min = float(np.min(mars))
    mar_max = float(np.max(mars))
    mar_range = mar_max - mar_min
    mar_median = float(np.median(mars))
    
    mar_diffs = [abs(b - a) for a, b in zip(mars, mars[1:])]
    mar_frame_diff_mean = float(np.mean(mar_diffs)) if mar_diffs else 0.0

    # Lip jitter mean
    lip_jitter_vals = []
    for prev_pts, curr_pts in zip(lip_points_per_frame, lip_points_per_frame[1:]):
        frame_dist = sum(_dist(p, c) for p, c in zip(prev_pts, curr_pts)) / len(prev_pts)
        lip_jitter_vals.append(frame_dist)
    lip_jitter_mean = float(np.mean(lip_jitter_vals)) if lip_jitter_vals else 0.0

    # --- Group B: 9 Facial Landmark Dynamics ---
    ear_mean = float(np.mean(ears)) if ears else 0.0
    ear_std = float(np.std(ears)) if ears else 0.0
    ear_min = float(np.min(ears)) if ears else 0.0
    # Blink rate: frames where EAR < 0.20
    blink_count = sum(1 for e in ears if e < 0.20) / (max(1, len(ears)) / fps)

    eyebrow_elev_mean = float(np.mean(eyebrow_elev_l + eyebrow_elev_r)) if eyebrow_elev_l else 0.0
    eyebrow_elev_std = float(np.std(eyebrow_elev_l + eyebrow_elev_r)) if eyebrow_elev_l else 0.0
    eyebrow_asym_mean = float(np.mean(eyebrow_asym)) if eyebrow_asym else 0.0

    # Mouth velocity variance
    lip_velocities = [abs(b - a) * fps for a, b in zip(mars, mars[1:])]
    lip_velocity_std = float(np.std(lip_velocities)) if lip_velocities else 0.0

    # Landmark stability (relative to nose tip)
    head_movements = [_dist(a, b) for a, b in zip(nose_positions, nose_positions[1:])]
    mean_head_mov = np.mean(head_movements) + 1e-6 if head_movements else 1.0
    landmark_stability = float(lip_jitter_mean / mean_head_mov)

    # --- Group C: 6 Temporal Motion Features ---
    motion_mag_mean = float(np.mean(motion_mags)) if motion_mags else 0.0
    motion_mag_std = float(np.std(motion_mags)) if motion_mags else 0.0
    mouth_motion_ratio = float(np.mean(mouth_motion_ratios)) if mouth_motion_ratios else 0.0
    motion_dir_entropy = float(np.mean(motion_entropies)) if motion_entropies else 0.0
    frame_diff_mean = float(np.mean(frame_diffs)) if frame_diffs else 0.0
    frame_diff_std = float(np.std(frame_diffs)) if frame_diffs else 0.0

    # --- Group D: 6 Facial Texture & Boundary Features ---
    tex_lap_mean = float(np.mean(texture_laps)) if texture_laps else 0.0
    tex_lap_std = float(np.std(texture_laps)) if texture_laps else 0.0
    boundary_contrast = float(np.mean(boundary_gradients)) if boundary_gradients else 0.0
    sat_mean = float(np.mean(color_sats)) if color_sats else 0.0
    sat_std = float(np.std(color_sats)) if color_sats else 0.0
    tex_diffs = [abs(b - a) for a, b in zip(texture_laps, texture_laps[1:])]
    temporal_tex_delta = float(np.mean(tex_diffs)) if tex_diffs else 0.0

    # --- Group E: 4 Audio-Visual Synchronization Features ---
    audio_rms = extract_audio_rms(video_path, target_fps=fps)
    min_len = min(len(mars), len(audio_rms))
    
    if min_len >= 10 and np.std(audio_rms[:min_len]) > 1e-5 and np.std(mars[:min_len]) > 1e-5:
        m_sig = (np.array(mars[:min_len]) - np.mean(mars[:min_len])) / (np.std(mars[:min_len]) + 1e-8)
        a_sig = (audio_rms[:min_len] - np.mean(audio_rms[:min_len])) / (np.std(audio_rms[:min_len]) + 1e-8)
        
        # 1. Zero-lag Pearson correlation
        pearson_corr = float(np.corrcoef(m_sig, a_sig)[0, 1])
        if np.isnan(pearson_corr): pearson_corr = 0.0

        # 2. Cross-correlation over window +/- 0.5s (e.g. +/- 12 frames at 25fps)
        window = int(0.5 * fps)
        xcorr = scipy.signal.correlate(m_sig, a_sig, mode='full') / min_len
        lags = scipy.signal.correlation_lags(min_len, min_len)
        valid_mask = (lags >= -window) & (lags <= window)
        
        valid_xcorr = xcorr[valid_mask]
        valid_lags = lags[valid_mask]
        
        if len(valid_xcorr) > 0:
            max_idx = np.argmax(np.abs(valid_xcorr))
            max_xcorr = float(valid_xcorr[max_idx])
            best_lag_ms = float((valid_lags[max_idx] / fps) * 1000.0)
        else:
            max_xcorr = 0.0
            best_lag_ms = 0.0

        # 3. Energy flux ratio: RMS energy when mouth is opening vs closed
        mouth_median = np.median(mars[:min_len])
        open_mask = np.array(mars[:min_len]) >= mouth_median
        e_open = np.mean(audio_rms[:min_len][open_mask]) if np.any(open_mask) else 1e-6
        e_closed = np.mean(audio_rms[:min_len][~open_mask]) if np.any(~open_mask) else 1e-6
        energy_flux_ratio = float(e_open / (e_closed + 1e-6))
    else:
        pearson_corr = 0.0
        max_xcorr = 0.0
        best_lag_ms = 0.0
        energy_flux_ratio = 1.0

    elapsed_s = time.time() - t0

    return {
        # Timing telemetry
        "elapsed_s": round(elapsed_s, 3),
        "frames_processed": frame_idx,
        "fps_processed": round(frame_idx / max(0.01, elapsed_s), 1),

        # Group A: 8 Baseline Features
        "vid_mar_mean": mar_mean,
        "vid_mar_std": mar_std,
        "vid_mar_min": mar_min,
        "vid_mar_max": mar_max,
        "vid_mar_range": mar_range,
        "vid_mar_median": mar_median,
        "vid_mar_frame_diff_mean": mar_frame_diff_mean,
        "vid_lip_jitter_mean": lip_jitter_mean,

        # Group B: 9 Facial Landmark Dynamics
        "vid_ear_mean": ear_mean,
        "vid_ear_std": ear_std,
        "vid_ear_min": ear_min,
        "vid_blink_count": blink_count,
        "vid_eyebrow_elevation_mean": eyebrow_elev_mean,
        "vid_eyebrow_elevation_std": eyebrow_elev_std,
        "vid_eyebrow_asymmetry_mean": eyebrow_asym_mean,
        "vid_lip_velocity_std": lip_velocity_std,
        "vid_landmark_stability": landmark_stability,

        # Group C: 6 Temporal Motion Features
        "vid_motion_mag_mean": motion_mag_mean,
        "vid_motion_mag_std": motion_mag_std,
        "vid_mouth_motion_ratio": mouth_motion_ratio,
        "vid_motion_direction_entropy": motion_dir_entropy,
        "vid_frame_diff_mean": frame_diff_mean,
        "vid_frame_diff_std": frame_diff_std,

        # Group D: 6 Facial Texture & Boundary Features
        "vid_texture_laplacian_mean": tex_lap_mean,
        "vid_texture_laplacian_std": tex_lap_std,
        "vid_boundary_gradient_contrast": boundary_contrast,
        "vid_color_saturation_mean": sat_mean,
        "vid_color_saturation_std": sat_std,
        "vid_temporal_texture_delta": temporal_tex_delta,

        # Group E: 4 Audio-Visual Synchronization Features
        "av_sync_pearson_corr": pearson_corr,
        "av_sync_max_cross_corr": max_xcorr,
        "av_sync_best_lag_ms": best_lag_ms,
        "av_sync_energy_flux_ratio": energy_flux_ratio,
    }

if __name__ == "__main__":
    test_vid = r"data\transcoded\FakeAVCeleb\real\RVrRA_Caucasian_(American)_men_id04073_00021.mp4"
    print("Testing expanded feature extractor on:", test_vid)
    feats = extract_expanded_features(test_vid, max_frames=150)
    for k, v in feats.items():
        print(f"  {k:32s}: {v}")
