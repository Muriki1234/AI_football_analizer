"""
bytetrack_adaptive_compensator.py - Stride-Adaptive ByteTrack Engine

Mathematical & Empirical Principle:
1. In ByteTrack, Kalman state transitions advance by dt = 1 step per call.
2. In supervision's ByteTrack implementation:
   max_time_lost = int(frame_rate / 30.0 * lost_track_buffer)
   This determines how many call steps an unobserved track persists before being purged.
3. In sports broadcast video with Stride = s (e.g. s=3 or s=4):
   If lost_track_buffer is kept at standard 30 (with frame_rate=25), max_time_lost is 25 steps.
   At stride 3, 25 steps = 75 video frames = 3.0 seconds!
   When a player runs off-screen or is occluded, a phantom Kalman track drifts blindly
   across the pitch for 3 full seconds at constant velocity. When another player arrives in
   that spatial neighborhood, the phantom track matches them, causing severe identity
   switches (IDSW) and track bleeding.
4. Conversely, setting an appropriate scale-adjusted buffer:
   step_buffer = max(4, int(round(base_buffer_frames / stride)))
   purges phantom tracks within 0.4~0.8s, eliminating ghost drift while preserving
   continuity during short occlusions.
"""

from __future__ import annotations
import logging
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import supervision as sv

logger = logging.getLogger(__name__)


class AdaptiveByteTracker:
    """
    Stride-aware wrapper around supervision.ByteTrack.
    Dynamically tunes track lifetime buffer and matching thresholds
    to maintain high tracking fidelity (HOTA / IDF1) and prevent ID switches
    under strided video detection.
    """

    def __init__(
        self,
        base_fps: float = 25.0,
        base_stride: int = 3,
        track_activation_threshold: float = 0.45,
        minimum_matching_threshold: float = 0.80,
        base_lost_buffer_frames: int = 15,
        minimum_consecutive_frames: int = 1,
    ):
        self.base_fps = float(base_fps)
        self.current_stride = max(1, int(base_stride))
        self.track_activation_threshold = track_activation_threshold
        self.minimum_matching_threshold = minimum_matching_threshold
        self.base_lost_buffer_frames = base_lost_buffer_frames
        self.minimum_consecutive_frames = minimum_consecutive_frames

        self._init_tracker()

    def _init_tracker(self) -> None:
        """Initializes ByteTrack with stride-scaled buffer parameters."""
        # Calculate appropriate step buffer based on stride
        # We want max_time_lost to be roughly (base_lost_buffer_frames / current_stride) steps
        target_steps = max(4, int(round(self.base_lost_buffer_frames / self.current_stride)))
        
        # Supervision computes: max_time_lost = int(frame_rate / 30.0 * lost_track_buffer)
        # To make max_time_lost == target_steps with frame_rate=30:
        # lost_track_buffer = target_steps
        self.step_buffer = target_steps

        self._previous_strong = None
        self.tracker = sv.ByteTrack(
            track_activation_threshold=self.track_activation_threshold,
            lost_track_buffer=self.step_buffer,
            minimum_matching_threshold=self.minimum_matching_threshold,
            frame_rate=30,
            minimum_consecutive_frames=self.minimum_consecutive_frames,
        )

    def update_stride(self, new_stride: int) -> None:
        """Updates stride on the fly if dynamic temporal stride modulation is active."""
        new_stride = max(1, int(new_stride))
        if new_stride != self.current_stride:
            self.current_stride = new_stride
            target_steps = max(4, int(round(self.base_lost_buffer_frames / self.current_stride)))
            self.step_buffer = target_steps
            self.tracker.max_time_lost = target_steps

    def update_with_detections(self, detections: sv.Detections) -> sv.Detections:
        """Proxies detection updates to the tuned ByteTrack instance."""
        previous = self._previous_strong
        self._previous_strong = None
        if detections is None or len(detections) == 0:
            return self.tracker.update_with_detections(sv.Detections.empty())
        scores = detections.confidence
        threshold = self.track_activation_threshold
        self._previous_strong = detections.xyxy[scores >= threshold + .1].copy()
        weak = (scores > .10) & (scores < threshold)
        if previous is None or not len(previous) or not weak.any() or threshold < .27:
            return self.tracker.update_with_detections(detections)

        # ByteTrack excludes unconfirmed tracks from its low-score pass. Permit
        # one unambiguous continuation, below the new-track threshold. Keep
        # actual detector scores for downstream filtering and audit.
        boxes = detections.xyxy
        lo = np.maximum(boxes[:, None, :2], previous[:, :2])
        hi = np.minimum(boxes[:, None, 2:], previous[:, 2:])
        overlap = np.prod(np.maximum(0, hi-lo), axis=2)
        areas = np.prod(boxes[:, 2:]-boxes[:, :2], axis=1)
        prev_areas = np.prod(previous[:, 2:]-previous[:, :2], axis=1)
        iou = overlap / np.maximum(1e-6, areas[:, None]+prev_areas-overlap)
        near = iou >= .5
        eligible = weak & (near.sum(axis=1) == 1) & (
            (iou >= .85) & (near.sum(axis=0) == 1)).any(axis=1)
        if not eligible.any():
            return self.tracker.update_with_detections(detections)
        proxy = detections[np.arange(len(detections))]
        proxy.confidence = scores.copy()
        proxy.confidence[eligible] = threshold + .09
        proxy.data["_raw_score"] = scores.copy()
        result = self.tracker.update_with_detections(proxy)
        if "_raw_score" in result.data:
            result.confidence = result.data.pop("_raw_score")
        return result

    def reset(self) -> None:
        """Resets tracker state."""
        self._init_tracker()


def interpolate_sparse_tracks(
    tracks_by_frame: List[Dict[int, Dict[str, Any]]],
    total_frames: int,
    max_gap_frames: int = 30,
) -> List[Dict[int, Dict[str, Any]]]:
    """Keep each detection intact. Only infer geometry between close observations."""
    output = [{} for _ in range(total_frames)]
    previous = {}
    for frame, detections in enumerate(tracks_by_frame):
        if frame >= total_frames:
            break
        for tid, item in (detections or {}).items():
            box = item.get("bbox")
            if (box is None or len(box) != 4 or not np.isfinite(box).all()
                    or box[2] <= box[0] or box[3] <= box[1]):
                continue
            output[frame][tid] = dict(item, bbox=list(box))
            if tid in previous:
                start = previous[tid]
                gap = frame - start
                if 1 < gap <= max_gap_frames:
                    left = output[start][tid]
                    for i in range(start + 1, frame):
                        t = (i - start) / gap
                        entry = {
                            "bbox": [round(float(a + t * (b - a)), 2)
                                     for a, b in zip(left["bbox"], box)],
                            "interpolated": True,
                            "observation_source": "track_interpolation",
                        }
                        for key in ("track_id", "class_id", "team"):
                            if key in item and item[key] == left.get(key):
                                entry[key] = item[key]
                        output[i][tid] = entry
            previous[tid] = frame
    return output
