"""
Task 5 V2: SyncNet Feature Extractor.
Matches the official Chung & Zisserman SyncNet pipeline:
- Video input: 224x224 RGB face/mouth region (5-frame temporal window)
- Audio input: 13-MFCC spectrogram patches (20 temporal steps per 5 frames)
- Pairwise cosine/euclidean distance across vshift offsets
"""

import os
import sys
import math
import tempfile
import subprocess
from pathlib import Path
from typing import Tuple, Optional

import cv2
import numpy as np
import scipy.io.wavfile as wavfile
import librosa
from scipy import signal
import torch
import torch.nn.functional as F

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, FACE_LANDMARKER_PATH, get_ffmpeg_binary
from src.phase8.syncnet_model import SyncNetWrapper, load_syncnet_model

# Canonical SyncNet input resolution
INPUT_RES = 224
V_FPS = 25
A_SAMPLE_RATE = 16000
V_SHIFT = 15  # +/- 15 frames search radius (+/- 600ms)

class SyncNetFeatureExtractor:
    def __init__(self, weights_path: Optional[Path] = None, device: Optional[torch.device] = None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        if weights_path is None:
            weights_path = DATA_DIR / "syncnet_weights" / "syncnet_v2.model"
            
        if not weights_path.exists():
            raise FileNotFoundError(f"SyncNet weights not found at: {weights_path}")
            
        self.model = load_syncnet_model(weights_path, device=self.device)
        
        # MediaPipe face landmarker for face/mouth bounding
        base_options = mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_PATH))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5
        )
        self.detector = mp_vision.FaceLandmarker.create_from_options(options)

    def _extract_audio_wav(self, video_path: str, temp_wav_path: str) -> bool:
        ffmpeg_bin = get_ffmpeg_binary()
        cmd = [
            ffmpeg_bin, "-y", "-i", video_path,
            "-vn", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(A_SAMPLE_RATE),
            temp_wav_path
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return res.returncode == 0 and os.path.exists(temp_wav_path) and os.path.getsize(temp_wav_path) > 0

    def extract_face_crops(self, video_path: str) -> np.ndarray:
        """Extracts 224x224 RGB lower face/mouth crops for each frame."""
        cap = cv2.VideoCapture(video_path)
        crops = []
        last_good_crop = None
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self.detector.detect(mp_img)
            
            crop = None
            if res.face_landmarks and len(res.face_landmarks) > 0:
                lms = res.face_landmarks[0]
                # Lower face / lip region
                lip_idx = [61, 291, 0, 17, 13, 14, 81, 178, 311, 402, 152, 234, 454]
                xs = [int(lms[i].x * w) for i in lip_idx]
                ys = [int(lms[i].y * h) for i in lip_idx]
                
                cx, cy = int(np.mean(xs)), int(np.mean(ys))
                box_size = max(int(max(xs) - min(xs)), int(max(ys) - min(ys)), 60)
                half = int(box_size * 1.0)
                
                x1, y1 = max(0, cx - half), max(0, cy - half)
                x2, y2 = min(w, cx + half), min(h, cy + half)
                
                if x2 > x1 and y2 > y1:
                    raw_crop = rgb[y1:y2, x1:x2]
                    crop = cv2.resize(raw_crop, (INPUT_RES, INPUT_RES))
                    last_good_crop = crop
            
            if crop is None:
                if last_good_crop is not None:
                    crop = last_good_crop
                else:
                    # Default: center 224x224 crop or resized full frame
                    crop = cv2.resize(rgb, (INPUT_RES, INPUT_RES))
                    
            crops.append(crop)
            
        cap.release()
        return np.array(crops)

    def extract_sync_features(self, video_path: str) -> dict:
        """
        Runs SyncNet cross-correlation and returns confidence and offset.
        sync_confidence: higher value = confident sync, lower = fake / desynchronized.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = os.path.join(tmp_dir, "audio.wav")
            has_audio = self._extract_audio_wav(video_path, wav_path)
            if not has_audio:
                return {
                    "sync_confidence": 0.0,
                    "sync_offset_frames": 0,
                    "sync_reliable": False
                }
                
            sample_rate, audio = wavfile.read(wav_path)
            
        crops = self.extract_face_crops(video_path)
        n_frames = len(crops)
        if n_frames < 5 + 2:
            return {
                "sync_confidence": 0.0,
                "sync_offset_frames": 0,
                "sync_reliable": False
            }
            
        # Audio MFCC extraction matching official SyncNet:
        # 13 MFCC coefficients, 25ms window, 10ms step (100 Hz feature rate)
        audio_float = audio.astype(np.float32)
        if np.max(np.abs(audio_float)) > 0:
            audio_float = audio_float / np.max(np.abs(audio_float))
            
        mfcc_feats = librosa.feature.mfcc(
            y=audio_float,
            sr=sample_rate,
            n_mfcc=13,
            n_fft=512,
            win_length=int(0.025 * sample_rate),
            hop_length=int(0.010 * sample_rate),
            center=False
        ).T
        
        # Audio and video alignment
        min_length = min(n_frames, math.floor(len(audio_float) / 640))
        lastframe = min_length - 5
        if lastframe <= 0:
            return {"sync_confidence": 0.0, "sync_offset_frames": 0, "sync_reliable": False}

        # Build visual batches
        v_inputs = []
        for i in range(lastframe):
            # 5 consecutive frames: (5, 224, 224, 3) -> transpose to (3, 5, 224, 224)
            win = crops[i : i + 5]
            win_t = np.transpose(win, (3, 0, 1, 2))
            v_inputs.append(win_t)
            
        v_tensor = torch.FloatTensor(np.array(v_inputs)) / 255.0
        v_tensor = v_tensor.to(self.device)
        
        # Build audio batches: 20 MFCC steps per 5-frame window
        a_inputs = []
        for i in range(lastframe):
            start_a = i * 4
            end_a = start_a + 20
            if end_a <= len(mfcc_feats):
                a_patch = mfcc_feats[start_a:end_a, :]  # (20, 13)
            else:
                a_patch = np.zeros((20, 13))
            a_inputs.append(a_patch.T)  # (13, 20)
            
        a_tensor = torch.FloatTensor(np.array(a_inputs)).unsqueeze(1)  # (B, 1, 13, 20)
        a_tensor = a_tensor.to(self.device)
        
        # Forward pass in batches
        batch_size = 20
        v_embeds = []
        a_embeds = []
        
        with torch.no_grad():
            for b in range(0, lastframe, batch_size):
                ve = self.model.forward_lip(v_tensor[b : b + batch_size])
                ae = self.model.forward_aud(a_tensor[b : b + batch_size])
                v_embeds.append(ve.cpu())
                a_embeds.append(ae.cpu())
                
        v_embeds = torch.cat(v_embeds, dim=0)  # (N, 1024)
        a_embeds = torch.cat(a_embeds, dim=0)  # (N, 1024)
        
        # Pairwise distance calculation matching official calc_pdist
        win_size = V_SHIFT * 2 + 1
        feat2p = F.pad(a_embeds, (0, 0, V_SHIFT, V_SHIFT))
        
        dists = []
        for i in range(len(v_embeds)):
            pdist = F.pairwise_distance(v_embeds[[i], :].repeat(win_size, 1), feat2p[i : i + win_size, :])
            dists.append(pdist)
            
        # Stack: (win_size, N)
        mdist = torch.mean(torch.stack(dists, 1), 1)
        minval, minidx = torch.min(mdist, 0)
        
        offset = V_SHIFT - minidx.item()
        conf = (torch.median(mdist) - minval).item()
        
        return {
            "sync_confidence": float(conf),
            "sync_offset_frames": int(offset),
            "sync_reliable": True
        }
