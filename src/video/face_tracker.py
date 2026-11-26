"""
Robust Automatic Face Detection and Frame-by-Frame Tracking Module.

Provides:
  - RobustFaceTracker: Production-grade face detection and persistent multi-face tracking.
  - TrackingResult: Structured output with tracking metrics, coverage, and kinematic frame data.

Key Capabilities:
  1. Automatic detection across arbitrary resolutions and aspect ratios (no squashing/distortion).
  2. Multi-face tracking with persistent track IDs (IoU + spatial proximity).
  3. Primary speaker identification based on face area, centrality, persistence, and MAR variance.
  4. Intelligent dropout recovery: coasts and interpolates across transient detection interruptions.
  5. Fallback adaptive contrast enhancement (CLAHE) for challenging lighting conditions.
  6. Strict tracking validation before deepfake assessment.
"""

import os
import cv2
import csv
import math
import time
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from src.config import FACE_LANDMARKER_PATH
from src.video.extract_features import (
    LIP_LANDMARK_INDICES, MOUTH_CORNER_LEFT, MOUTH_CORNER_RIGHT, VERTICAL_PAIRS
)
from src.audit.extract_transcoded_features import VIDEO_HEADER

def _euclidean(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def compute_mar_from_points(pts: Dict[int, Tuple[float, float]]) -> float:
    """Compute Mouth Aspect Ratio (MAR) from a dict/list of (x, y) landmark points."""
    if MOUTH_CORNER_LEFT not in pts or MOUTH_CORNER_RIGHT not in pts:
        return 0.0
    horizontal = _euclidean(pts[MOUTH_CORNER_LEFT], pts[MOUTH_CORNER_RIGHT])
    if horizontal <= 1e-6:
        return 0.0
    vertical_sum = sum(_euclidean(pts[a], pts[b]) for a, b in VERTICAL_PAIRS if a in pts and b in pts)
    return vertical_sum / (3.0 * horizontal)

def _compute_iou(boxA: Tuple[float, float, float, float], boxB: Tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union between two bounding boxes [x1, y1, x2, y2]."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interWidth = max(0.0, xB - xA)
    interHeight = max(0.0, yB - yA)
    interArea = interWidth * interHeight

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    unionArea = boxAArea + boxBArea - interArea

    if unionArea <= 1e-6:
        return 0.0
    return interArea / unionArea

@dataclass
class FaceObservation:
    frame_idx: int
    timestamp_ms: float
    bbox: Tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax) normalized [0, 1]
    center: Tuple[float, float]
    area: float
    mar: float
    lip_points: List[Tuple[float, float]]  # 39 (x, y) lip coordinates
    is_interpolated: bool = False

@dataclass
class FaceTrack:
    track_id: int
    observations: Dict[int, FaceObservation] = field(default_factory=dict)
    last_frame_idx: int = -1
    last_bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    last_center: Tuple[float, float] = (0.5, 0.5)
    missed_count: int = 0
    total_detections: int = 0

    def add_observation(self, obs: FaceObservation):
        self.observations[obs.frame_idx] = obs
        self.last_frame_idx = obs.frame_idx
        self.last_bbox = obs.bbox
        self.last_center = obs.center
        self.missed_count = 0
        if not obs.is_interpolated:
            self.total_detections += 1

    def compute_prominence(self, total_frames: int) -> float:
        """Compute score representing how likely this track is the primary speaking subject."""
        if not self.observations or total_frames <= 0:
            return 0.0

        presence_ratio = len(self.observations) / float(total_frames)
        avg_area = np.mean([obs.area for obs in self.observations.values()])
        
        # Centrality: distance from center (0.5, 0.5)
        dists = [math.sqrt((obs.center[0] - 0.5)**2 + (obs.center[1] - 0.5)**2) for obs in self.observations.values()]
        avg_dist = np.mean(dists) if dists else 0.5
        centrality = max(0.0, 1.0 - (avg_dist * 2.0))

        # Dynamic mouth motion (speaking subjects have non-zero MAR variance)
        mars = [obs.mar for obs in self.observations.values()]
        mar_std = float(np.std(mars)) if len(mars) > 1 else 0.0
        speaking_activity = min(1.0, mar_std * 10.0)

        # Weighted combination
        score = (presence_ratio * 0.40) + (min(1.0, avg_area * 5.0) * 0.30) + (centrality * 0.15) + (speaking_activity * 0.15)
        return float(score)

@dataclass
class TrackingResult:
    total_frames: int
    tracked_frames: int
    coverage: float
    is_valid: bool
    reasons: List[str]
    primary_track_id: Optional[int]
    total_tracks_found: int
    csv_rows: List[List[Any]]
    timings_s: Dict[str, float]

class RobustFaceTracker:
    def __init__(
        self,
        model_path: Optional[str] = None,
        max_faces: int = 4,
        min_detection_confidence: float = 0.25,
        max_coasting_gap: int = 6,
        max_reid_gap: int = 40,
        target_processing_dim: int = 720
    ):
        self.model_path = model_path or str(FACE_LANDMARKER_PATH)
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"MediaPipe Face Landmarker asset missing: {self.model_path}")
        
        self.max_faces = max_faces
        self.min_detection_confidence = min_detection_confidence
        self.max_coasting_gap = max_coasting_gap
        self.max_reid_gap = max_reid_gap
        self.target_processing_dim = target_processing_dim

    def _build_landmarker(self) -> mp_vision.FaceLandmarker:
        base_options = mp_python.BaseOptions(model_asset_path=self.model_path)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=self.max_faces,
            min_face_detection_confidence=self.min_detection_confidence,
            min_face_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_detection_confidence,
        )
        return mp_vision.FaceLandmarker.create_from_options(options)

    def _detect_faces_in_frame(
        self,
        landmarker: mp_vision.FaceLandmarker,
        frame_bgr: np.ndarray
    ) -> List[Tuple[Tuple[float, float, float, float], Tuple[float, float], float, float, List[Tuple[float, float]]]]:
        """
        Run detection with optional adaptive contrast fallback.
        Returns list of (bbox, center, area, mar, lip_points).
        """
        h, w = frame_bgr.shape[:2]
        
        # Scale preserving exact aspect ratio if larger than target dim
        scale = 1.0
        if max(h, w) > self.target_processing_dim:
            scale = self.target_processing_dim / float(max(h, w))
            proc_w = int(round(w * scale))
            proc_h = int(round(h * scale))
            proc_bgr = cv2.resize(frame_bgr, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        else:
            proc_bgr = frame_bgr

        def extract_from_rgb(rgb_data: np.ndarray):
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_data)
            res = landmarker.detect(mp_img)
            results = []
            if res.face_landmarks:
                for face_pts in res.face_landmarks:
                    xs = [pt.x for pt in face_pts]
                    ys = [pt.y for pt in face_pts]
                    xmin, xmax = min(xs), max(xs)
                    ymin, ymax = min(ys), max(ys)
                    bbox = (xmin, ymin, xmax, ymax)
                    center = ((xmin + xmax) / 2.0, (ymin + ymax) / 2.0)
                    area = (xmax - xmin) * (ymax - ymin)

                    pts_dict = {i: (face_pts[i].x, face_pts[i].y) for i in range(len(face_pts))}
                    mar = compute_mar_from_points(pts_dict)
                    lip_pts = [(face_pts[idx].x, face_pts[idx].y) for idx in LIP_LANDMARK_INDICES]
                    results.append((bbox, center, area, mar, lip_pts))
            return results

        # Pass 1: Standard RGB detection
        rgb1 = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
        detections = extract_from_rgb(rgb1)
        if detections:
            return detections

        # Pass 2: Adaptive CLAHE fallback for difficult lighting / shadows / backlight
        try:
            lab = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            enhanced_lab = cv2.merge((cl, a, b))
            enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
            rgb2 = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
            detections = extract_from_rgb(rgb2)
        except Exception:
            pass

        return detections

    def track_video(
        self,
        video_path: str,
        max_frames: int = 450,
        output_csv_path: Optional[str] = None
    ) -> TrackingResult:
        """
        Execute reliable frame-by-frame face detection and persistent tracking across an uploaded video.
        """
        t_start = time.time()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_step_ms = 1000.0 / fps

        landmarker = self._build_landmarker()

        tracks: Dict[int, FaceTrack] = {}
        next_track_id = 1
        frame_idx = 0
        timestamp_ms = 0.0

        try:
            while cap.isOpened() and frame_idx < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1

                # 1. Detect all faces in current frame
                raw_dets = self._detect_faces_in_frame(landmarker, frame)

                # 2. Match detections with active and dormant tracks
                matched_track_ids = set()
                unmatched_dets = []

                for bbox, center, area, mar, lip_pts in raw_dets:
                    best_match_id = None
                    best_match_score = -1.0

                    # 2a. Match against active tracks first (IoU + proximity)
                    for tid, track in tracks.items():
                        if tid in matched_track_ids:
                            continue
                        if track.missed_count > self.max_coasting_gap:
                            continue

                        iou = _compute_iou(bbox, track.last_bbox)
                        dist = math.sqrt((center[0] - track.last_center[0])**2 + (center[1] - track.last_center[1])**2)

                        if iou > 0.20:
                            score = iou
                        elif dist < 0.25:
                            score = 0.20 + (0.25 - dist)
                        else:
                            score = -1.0

                        if score > best_match_score:
                            best_match_score = score
                            best_match_id = tid

                    # 2b. If no active track matched, check dormant tracks (re-identification across cuts/dropouts)
                    if best_match_id is None:
                        for tid, track in tracks.items():
                            if tid in matched_track_ids:
                                continue
                            if track.missed_count > self.max_reid_gap:
                                continue

                            last_obs = track.observations[track.last_frame_idx]
                            dist = math.sqrt((center[0] - track.last_center[0])**2 + (center[1] - track.last_center[1])**2)
                            area_ratio = min(area, last_obs.area) / (max(area, last_obs.area) + 1e-6)

                            if dist < 0.35 and area_ratio > 0.30:
                                score = 0.15 + (0.35 - dist) * area_ratio
                                if score > best_match_score:
                                    best_match_score = score
                                    best_match_id = tid

                    if best_match_id is not None:
                        obs = FaceObservation(
                            frame_idx=frame_idx,
                            timestamp_ms=timestamp_ms,
                            bbox=bbox,
                            center=center,
                            area=area,
                            mar=mar,
                            lip_points=lip_pts,
                            is_interpolated=False
                        )
                        tracks[best_match_id].add_observation(obs)
                        matched_track_ids.add(best_match_id)
                    else:
                        unmatched_dets.append((bbox, center, area, mar, lip_pts))

                # 3. Create new tracks for unmatched detections
                for bbox, center, area, mar, lip_pts in unmatched_dets:
                    new_track = FaceTrack(track_id=next_track_id)
                    obs = FaceObservation(
                        frame_idx=frame_idx,
                        timestamp_ms=timestamp_ms,
                        bbox=bbox,
                        center=center,
                        area=area,
                        mar=mar,
                        lip_points=lip_pts,
                        is_interpolated=False
                    )
                    new_track.add_observation(obs)
                    tracks[next_track_id] = new_track
                    matched_track_ids.add(next_track_id)
                    next_track_id += 1

                # 4. Coasting for active tracks that missed detection in this frame
                for tid, track in tracks.items():
                    if tid not in matched_track_ids and track.observations:
                        track.missed_count += 1
                        if track.missed_count <= self.max_coasting_gap:
                            # Coast with last known observation
                            last_obs = track.observations[track.last_frame_idx]
                            coasted_obs = FaceObservation(
                                frame_idx=frame_idx,
                                timestamp_ms=timestamp_ms,
                                bbox=last_obs.bbox,
                                center=last_obs.center,
                                area=last_obs.area,
                                mar=last_obs.mar,
                                lip_points=list(last_obs.lip_points),
                                is_interpolated=True
                            )
                            track.observations[frame_idx] = coasted_obs

                timestamp_ms += frame_step_ms

        finally:
            cap.release()
            landmarker.close()

        total_frames = frame_idx

        # 5. Interpolate brief dropouts within each track
        for track in tracks.values():
            if len(track.observations) >= 2:
                obs_dict = track.observations
                sorted_f_indices = sorted(obs_dict.keys())
                for i in range(len(sorted_f_indices) - 1):
                    f_curr = sorted_f_indices[i]
                    f_next = sorted_f_indices[i + 1]
                    gap = f_next - f_curr
                    if 1 < gap <= self.max_coasting_gap:
                        curr_obs = obs_dict[f_curr]
                        next_obs = obs_dict[f_next]
                        for step in range(1, gap):
                            interp_f = f_curr + step
                            alpha = step / float(gap)
                            interp_ts = curr_obs.timestamp_ms + alpha * (next_obs.timestamp_ms - curr_obs.timestamp_ms)
                            interp_mar = curr_obs.mar + alpha * (next_obs.mar - curr_obs.mar)
                            interp_lips = []
                            for pA, pB in zip(curr_obs.lip_points, next_obs.lip_points):
                                ix = pA[0] + alpha * (pB[0] - pA[0])
                                iy = pA[1] + alpha * (pB[1] - pA[1])
                                interp_lips.append((ix, iy))
                            interp_box = (
                                curr_obs.bbox[0] + alpha * (next_obs.bbox[0] - curr_obs.bbox[0]),
                                curr_obs.bbox[1] + alpha * (next_obs.bbox[1] - curr_obs.bbox[1]),
                                curr_obs.bbox[2] + alpha * (next_obs.bbox[2] - curr_obs.bbox[2]),
                                curr_obs.bbox[3] + alpha * (next_obs.bbox[3] - curr_obs.bbox[3]),
                            )
                            interp_center = (
                                (interp_box[0] + interp_box[2]) / 2.0,
                                (interp_box[1] + interp_box[3]) / 2.0
                            )
                            obs_dict[interp_f] = FaceObservation(
                                frame_idx=interp_f,
                                timestamp_ms=interp_ts,
                                bbox=interp_box,
                                center=interp_center,
                                area=curr_obs.area,
                                mar=interp_mar,
                                lip_points=interp_lips,
                                is_interpolated=True
                            )

        # 6. Prominence Scoring & Dominant Face Selection Across Frames
        prominences = {tid: t.compute_prominence(total_frames) for tid, t in tracks.items()}
        primary_track_id = max(prominences, key=prominences.get) if prominences else None

        # For every frame, select the observation from the most prominent track active in that frame
        frame_to_best_obs: Dict[int, FaceObservation] = {}
        for f in range(1, total_frames + 1):
            candidates = []
            for tid, t in tracks.items():
                if f in t.observations:
                    candidates.append((prominences[tid], t.observations[f]))
            if candidates:
                candidates.sort(key=lambda c: c[0], reverse=True)
                frame_to_best_obs[f] = candidates[0][1]

        # 7. Generate CSV Rows conforming to VIDEO_HEADER
        csv_rows = []
        for f_idx in sorted(frame_to_best_obs.keys()):
            obs = frame_to_best_obs[f_idx]
            xs = [pt[0] for pt in obs.lip_points]
            ys = [pt[1] for pt in obs.lip_points]
            row = [f_idx, round(obs.timestamp_ms, 1), round(obs.mar, 5)] + xs + ys
            csv_rows.append(row)

        if output_csv_path and csv_rows:
            os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
            with open(output_csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(VIDEO_HEADER)
                writer.writerows(csv_rows)

        # 8. Validation Diagnostics
        tracked_frames = len(csv_rows)
        coverage = (tracked_frames / float(total_frames)) if total_frames > 0 else 0.0

        reasons = []
        is_valid = True

        if total_frames == 0:
            is_valid = False
            reasons.append("video contains no decodable frames")
        elif tracked_frames == 0:
            is_valid = False
            reasons.append("no face detected in video")
        elif tracked_frames < 10:
            is_valid = False
            reasons.append("fewer than 10 frames with valid face tracking")
        elif coverage < 0.50:
            is_valid = False
            reasons.append(f"face tracking is below 50% of analysed frames ({coverage*100:.1f}%)")

        total_time_s = round(time.time() - t_start, 3)

        return TrackingResult(
            total_frames=total_frames,
            tracked_frames=tracked_frames,
            coverage=round(coverage, 3),
            is_valid=is_valid,
            reasons=reasons,
            primary_track_id=primary_track_id,
            total_tracks_found=len(tracks),
            csv_rows=csv_rows,
            timings_s={"face_tracking_s": total_time_s}
        )
