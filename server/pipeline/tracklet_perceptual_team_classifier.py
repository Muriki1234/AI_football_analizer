"""
tracklet_perceptual_team_classifier.py
======================================
Perceptual CIE Lab Tracklet Team Clustering & Grass Rejection Engine.

Solves the systemic team assignment breakdown:
1. Replaces sparse fixed-grid sampling (e.g. 21 frames out of 25,000) with a
   continuous per-tracklet keyframe reservoir.
2. Extracts torso ROIs with robust Otsu/HSV turf and shadow rejection.
3. Converts color signatures to CIE L*a*b* space where Euclidean distance
   corresponds to true human perceptual color difference (Delta E).
4. Employs K-Means++ with outlier detection to isolate goalkeepers and referees
   from outfield team clusters.
5. Provides spatial-temporal continuity and explicit confidence scores, eliminating
   the naive `player_final_team.get(pid, 1)` default bias that previously polluted
   downstream possession, passes, compactness, and minimap rendering.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np


@dataclass
class TorsoSample:
    frame_idx: int
    lab_median: np.ndarray  # shape (3,) float32 [L, a, b]
    quality_score: float
    grass_ratio: float
    pixel_count: int


@dataclass
class TrackletProfile:
    track_id: int
    samples: List[TorsoSample] = field(default_factory=list)
    max_samples: int = 15
    last_bbox: Optional[Sequence[float]] = None
    last_frame_idx: int = -1
    last_centroid: Optional[Tuple[float, float]] = None

    def add_sample(self, sample: TorsoSample) -> None:
        if len(self.samples) < self.max_samples:
            self.samples.append(sample)
        else:
            # Replace the lowest quality sample if the new one is better
            min_idx = int(np.argmin([s.quality_score for s in self.samples]))
            if sample.quality_score > self.samples[min_idx].quality_score:
                self.samples[min_idx] = sample

    def get_aggregate_lab(self) -> Optional[np.ndarray]:
        if not self.samples:
            return None
        weights = np.array([max(1e-4, s.quality_score) for s in self.samples], dtype=np.float32)
        weights /= np.sum(weights)
        labs = np.array([s.lab_median for s in self.samples], dtype=np.float32)
        return np.sum(labs * weights[:, None], axis=0)


def delta_e_cie76(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """Euclidean distance in CIE L*a*b* color space."""
    return float(np.linalg.norm(lab1 - lab2))


def lab_to_bgr(lab: np.ndarray) -> np.ndarray:
    """Convert a single CIE L*a*b* vector (L in [0, 255], a in [0, 255], b in [0, 255]) to BGR uint8."""
    lab_uint8 = np.clip(np.round(lab), 0, 255).astype(np.uint8).reshape((1, 1, 3))
    bgr = cv2.cvtColor(lab_uint8, cv2.COLOR_Lab2BGR)
    return bgr.reshape((3,))


def lab_to_hex(lab: np.ndarray) -> str:
    """Convert Lab color to #RRGGBB hex string."""
    bgr = lab_to_bgr(lab)
    r, g, b = int(bgr[2]), int(bgr[1]), int(bgr[0])
    return f"#{r:02x}{g:02x}{b:02x}"


def run_kmeans_pp(
    data: np.ndarray,
    k: int = 2,
    n_init: int = 15,
    max_iter: int = 50,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    K-Means++ clustering implementation with multiple initializations.
    Returns (centroids, labels, inertia).
    """
    n_samples, n_features = data.shape
    if n_samples <= k:
        centroids = np.zeros((k, n_features), dtype=np.float32)
        centroids[:n_samples] = data
        labels = np.arange(n_samples, dtype=np.int32)
        return centroids, labels, 0.0

    rng = np.random.RandomState(random_seed)
    best_inertia = float("inf")
    best_centroids = np.zeros((k, n_features), dtype=np.float32)
    best_labels = np.zeros(n_samples, dtype=np.int32)

    for _ in range(n_init):
        # K-Means++ initialization
        first_idx = rng.randint(0, n_samples)
        centroids = [data[first_idx]]
        for _ in range(1, k):
            dist_sq = np.min(
                np.array([np.sum((data - c) ** 2, axis=1) for c in centroids]), axis=0
            )
            sum_dist = float(np.sum(dist_sq))
            if sum_dist <= 1e-9:
                prob = np.ones(n_samples, dtype=np.float64) / n_samples
            else:
                prob = dist_sq.astype(np.float64) / sum_dist
                prob /= np.sum(prob)
            next_idx = rng.choice(n_samples, p=prob)
            centroids.append(data[next_idx])
        centroids = np.array(centroids, dtype=np.float32)

        # Standard Lloyd iterations
        labels = np.zeros(n_samples, dtype=np.int32)
        inertia = 0.0
        for _ in range(max_iter):
            # Compute distances to centroids
            dists_sq = np.zeros((n_samples, k), dtype=np.float32)
            for j in range(k):
                dists_sq[:, j] = np.sum((data - centroids[j]) ** 2, axis=1)
            new_labels = np.argmin(dists_sq, axis=1)

            # Recompute centroids
            new_centroids = np.zeros_like(centroids)
            for j in range(k):
                mask = new_labels == j
                if np.any(mask):
                    new_centroids[j] = np.mean(data[mask], axis=0)
                else:
                    new_centroids[j] = centroids[j]

            if np.all(labels == new_labels) and np.allclose(centroids, new_centroids, atol=1e-3):
                break
            labels = new_labels
            centroids = new_centroids

        # Calculate final inertia
        inertia = float(np.sum(np.min(dists_sq, axis=1)))
        if inertia < best_inertia:
            best_inertia = inertia
            best_centroids = centroids.copy()
            best_labels = labels.copy()

    return best_centroids, best_labels, best_inertia


class TrackletPerceptualTeamClassifier:
    """
    Robust multi-frame CIE Lab team assigner for sports tracking.
    """

    def __init__(
        self,
        min_samples_per_track: int = 1,
        torso_vertical_ratio: Tuple[float, float] = (0.15, 0.50),
        torso_horizontal_ratio: Tuple[float, float] = (0.20, 0.80),
        grass_hue_range: Tuple[int, int] = (35, 85),
        grass_sat_min: int = 40,
        grass_val_min: int = 30,
        outlier_cluster_threshold_de: float = 38.0,
    ) -> None:
        self.min_samples_per_track = min_samples_per_track
        self.torso_vertical_ratio = torso_vertical_ratio
        self.torso_horizontal_ratio = torso_horizontal_ratio
        self.grass_hue_range = grass_hue_range
        self.grass_sat_min = grass_sat_min
        self.grass_val_min = grass_val_min
        self.outlier_cluster_threshold_de = outlier_cluster_threshold_de

        self.tracklets: Dict[int, TrackletProfile] = {}
        self.is_fitted: bool = False
        self._lab_weights = np.ones(3, dtype=np.float32)
        self.team_centroids_lab: Optional[np.ndarray] = None  # shape (2, 3)
        self.team_assignments: Dict[int, Dict[str, Any]] = {}
        self.team_colors_hex: Dict[str, str] = {"team_1": "#3b82f6", "team_2": "#ef4444"}

    def add_observation(
        self,
        frame_idx: int,
        track_id: int,
        bbox: Sequence[float],
        frame_bgr: np.ndarray,
        field_mask: Optional[np.ndarray] = None,
        *, track_row=None,
    ) -> bool:
        """
        Extract torso ROI from player bounding box, filter grass, and record Lab color sample.
        Returns True if a valid sample was extracted, False otherwise.
        """
        if track_id not in self.tracklets:
            self.tracklets[track_id] = TrackletProfile(track_id=track_id)

        profile = self.tracklets[track_id]
        profile.last_bbox = bbox
        profile.last_frame_idx = frame_idx
        cx = (bbox[0] + bbox[2]) * 0.5
        cy = (bbox[1] + bbox[3]) * 0.5
        profile.last_centroid = (cx, cy)

        h, w = frame_bgr.shape[:2]
        x1 = max(0, int(round(bbox[0])))
        y1 = max(0, int(round(bbox[1])))
        x2 = min(w, int(round(bbox[2])))
        y2 = min(h, int(round(bbox[3])))

        bw = x2 - x1
        bh = y2 - y1
        if bw < 8 or bh < 16:
            return False

        # Extract central torso ROI
        tx1 = max(0, int(x1 + bw * self.torso_horizontal_ratio[0]))
        tx2 = min(w, int(x1 + bw * self.torso_horizontal_ratio[1]))
        ty1 = max(0, int(y1 + bh * self.torso_vertical_ratio[0]))
        ty2 = min(h, int(y1 + bh * self.torso_vertical_ratio[1]))

        if (tx2 - tx1) < 4 or (ty2 - ty1) < 4:
            return False

        torso_bgr = frame_bgr[ty1:ty2, tx1:tx2]

        # Grass mask generation via HSV
        torso_hsv = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2HSV)
        grass_mask = cv2.inRange(
            torso_hsv,
            (self.grass_hue_range[0], self.grass_sat_min, self.grass_val_min),
            (self.grass_hue_range[1], 255, 255),
        )

        # Dry or sunlit turf can be yellower than the fixed HSV grass range.
        # Require a consistent local background on both sides before removing
        # matching pixels. Preserve brighter yellow shirts on ochre pitches.
        torso_lab = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2Lab)
        flank = max(4, bw // 2)
        if x1 >= flank and x2 + flank <= w:
            strips = np.stack([frame_bgr[ty1:ty2, x1-flank:x1],
                               frame_bgr[ty1:ty2, x2:x2+flank]])
            samples = strips.reshape(2, -1, 3)
            hsv = cv2.cvtColor(samples, cv2.COLOR_BGR2HSV)
            turf = ((hsv[:, :, 0] >= 22) & (hsv[:, :, 0] <= 85)
                    & (hsv[:, :, 1] >= self.grass_sat_min)
                    & (hsv[:, :, 2] >= self.grass_val_min))
            if np.all(turf.mean(axis=1) >= .55):
                labs = cv2.cvtColor(samples, cv2.COLOR_BGR2Lab)
                sides = np.array([np.median(side[mask], axis=0) for side, mask in zip(labs, turf)])
                if np.linalg.norm(sides[0] - sides[1]) <= 22:
                    background = np.linalg.norm(torso_lab - sides.mean(axis=0), axis=2) <= 20
                    grass_mask[background] = 255

        # Incorporate external field mask if available
        if field_mask is not None:
            field_roi = field_mask[ty1:ty2, tx1:tx2]
            grass_mask = cv2.bitwise_or(grass_mask, cv2.bitwise_not(field_roi))

        total_pixels = torso_bgr.shape[0] * torso_bgr.shape[1]
        grass_pixels = int(np.count_nonzero(grass_mask))
        grass_ratio = grass_pixels / max(1, total_pixels)

        # Non-grass jersey pixels
        jersey_mask = cv2.bitwise_not(grass_mask)
        valid_pixel_count = int(np.count_nonzero(jersey_mask))

        if valid_pixel_count < 10 or grass_ratio > 0.85:
            # Too much grass or too few jersey pixels
            return False

        jersey_pixels_lab = torso_lab[jersey_mask > 0]

        # Use median in Lab space for extreme outlier/number printing resilience
        lab_median = np.median(jersey_pixels_lab, axis=0).astype(np.float32)

        # Compute sample quality score
        area_factor = min(1.0, math.sqrt(valid_pixel_count) / 30.0)
        purity_factor = 1.0 - grass_ratio
        std_contrast = float(np.mean(np.std(jersey_pixels_lab, axis=0)))
        # Prefer moderate contrast (jersey texture) over flat saturation
        contrast_factor = min(1.0, std_contrast / 20.0)
        quality_score = float(area_factor * 0.5 + purity_factor * 0.3 + contrast_factor * 0.2)

        sample = TorsoSample(
            frame_idx=frame_idx,
            lab_median=lab_median,
            quality_score=quality_score,
            grass_ratio=grass_ratio,
            pixel_count=valid_pixel_count,
        )
        if track_row is not None:
            track_row["_kit_sample"] = sample
        profile.add_sample(sample)
        return True

    def bootstrap_missing_profiles(self, frames, players):
        """Sample only real player boxes for IDs missing live colour evidence."""
        known = {pid for pid, profile in self.tracklets.items() if profile.samples}
        for frame, image in frames.items():
            if image is None or not 0 <= frame < len(players):
                continue
            for pid, row in players[frame].items():
                if pid in known or row.get("interpolated") or row.get("is_estimated"):
                    continue
                box = row.get("bbox")
                if box is not None and len(box) == 4:
                    self.add_observation(frame, pid, box, image)

    def collect_frame(self, frame_idx, rows, image):
        """Keep the current torso observation until sparse tracks are split."""
        from .assistant_official import collect_flag_signals
        collect_flag_signals(rows, image)
        for pid, row in rows.items():
            self.add_observation(frame_idx, pid, row["bbox"], image, track_row=row)

    @staticmethod
    def _persistent_team_change(chroma, history, i, stride, centers):
        """Check both kits over longer windows when brightness is unreliable."""
        if centers is None or i < 10 or i + 10 > len(history):
            return False
        if history[i+9].frame_idx - history[i-10].frame_idx > 25 * stride:
            return False
        if history[i].frame_idx - history[i-1].frame_idx > 2 * stride:
            return False
        teams = []
        for window, edge in ((chroma[i-10:i], -1), (chroma[i:i+10], 0)):
            median = np.median(window, axis=0)
            scatter = np.linalg.norm(window - median, axis=1)
            if scatter[edge] > 10 or np.count_nonzero(scatter <= 10) < 7:
                return False
            distances = np.linalg.norm(centers - median, axis=1)
            if distances.min() > 10 or distances.max() - distances.min() < 15:
                return False
            teams.append(np.argmin(distances))
        return teams[0] != teams[1]

    def split_kit_changes(self, tracks, stride):
        """Break a ByteTrack ID at a sustained chroma discontinuity, before interpolation."""
        samples = {}
        players = tracks["players"]
        next_id = 1 + max((int(pid) for group in players for pid in group), default=0)
        for group in players:
            for pid, row in group.items():
                sample = row.pop("_kit_sample", None)
                if sample is not None:
                    samples.setdefault(pid, []).append(sample)

        self.stitch_teams = {}
        centers = None
        if len(self.tracklets) >= 8:
            provisional = TrackletPerceptualTeamClassifier()
            provisional.tracklets = self.tracklets
            if provisional.fit().get("lightness_weight", 1) < 1:
                centers = provisional.team_centroids_lab[:, 1:]
        splits = {}
        for pid, history in samples.items():
            if len(history) < 6:
                continue
            # Ignore lightness changes from shadows. Demand a sharp transition
            # and three consistent measurements on each side, not a single flash.
            chroma = np.array([s.lab_median[1:] for s in history])
            jumps = np.linalg.norm(np.diff(chroma, axis=0), axis=1)
            last = 0
            for i in np.flatnonzero(jumps >= (15 if centers is not None else 24)) + 1:
                if i-last >= 10 and self._persistent_team_change(chroma, history, i, stride, centers):
                    splits.setdefault(pid, {})[history[i].frame_idx] = next_id
                    next_id += 1
                    last = i
                    continue
                if jumps[i-1] < 24:
                    continue
                if i-last < 3 or i+3 > len(history):
                    continue
                gap = history[i].frame_idx - history[i-1].frame_idx
                if gap > 2 * stride:
                    # Reacquisition after occlusion needs stronger evidence than
                    # adjacent frames. Require two dense, stable colour runs.
                    if (gap > 10 * stride or i-last < 4 or i+4 > len(history)
                            or history[i-1].frame_idx - history[i-4].frame_idx != 3 * stride
                            or history[i+3].frame_idx - history[i].frame_idx != 3 * stride
                            or jumps[i-1] < 36):
                        continue
                    left, right = chroma[i-4:i], chroma[i:i+4]
                    if np.linalg.norm(left.mean(axis=0)-right.mean(axis=0)) < 36:
                        continue
                else:
                    if history[i+2].frame_idx - history[i-3].frame_idx > 6 * stride:
                        continue
                    left, right = chroma[i-3:i], chroma[i:i+3]
                a, b = left.mean(axis=0), right.mean(axis=0)
                if (np.linalg.norm(a-b) < 28 or np.linalg.norm(left-a, axis=1).max() > 12
                        or np.linalg.norm(right-b, axis=1).max() > 12):
                    continue
                splits.setdefault(pid, {})[history[i].frame_idx] = next_id
                next_id += 1
                last = i

        # Rebuild only affected profiles. Do not carry the old team's votes forward.
        for pid, changes in splits.items():
            current = pid
            self.tracklets[pid] = TrackletProfile(pid)
            for sample in samples[pid]:
                if sample.frame_idx in changes:
                    current = changes[sample.frame_idx]
                    self.tracklets[current] = TrackletProfile(current)
                self.tracklets[current].add_sample(sample)
        if splits:
            mapping = {}
            for i, group in enumerate(players):
                for pid in list(group):
                    if pid not in splits:
                        continue
                    if i in splits[pid]:
                        mapping[pid] = splits[pid][i]
                    if pid in mapping:
                        current = mapping[pid]
                        row = group.pop(pid)
                        row["track_id"] = current
                        group[current] = row
                        evidence = tracks.get("player_detection_evidence", {}).get(i, {})
                        for obs in evidence.get("observations", []):
                            if obs.get("track_id") == pid:
                                obs["track_id"] = current
        # The stitcher can otherwise join a newly split player to a different
        # opponent whose full Lab distance is below the generic threshold.
        if centers is not None:
            # Sample across the full segment. Top quality alone can favor
            # short occlusions over the dominant kit in backlit footage.
            segments = {}
            for pid, history in samples.items():
                current = pid
                for sample in history:
                    current = splits.get(pid, {}).get(sample.frame_idx, current)
                    segments.setdefault(current, []).append(sample)
            for pid, history in segments.items():
                profile = self.tracklets[pid]
                if len(history) > profile.max_samples:
                    bins = np.array_split(np.arange(len(history)), profile.max_samples)
                    profile.samples = []
                    for indices in bins:
                        labs = np.array([history[j].lab_median for j in indices])
                        distance = np.linalg.norm(labs - np.median(labs, axis=0), axis=1)
                        profile.samples.append(history[indices[np.argmin(distance)]])
                color = profile.get_aggregate_lab()
                if color is None or len(profile.samples) < 3:
                    continue
                distances = np.linalg.norm(centers - color[1:], axis=1)
                if distances.min() <= 10 and distances.max() - distances.min() >= 15:
                    self.stitch_teams[pid] = int(np.argmin(distances)) + 1
        return splits

    def fit(self) -> Dict[str, Any]:
        """
        Cluster tracklets into Team 1 and Team 2, identifying Goalkeepers and Referees.
        """
        self.team_assignments.clear()
        self._lab_weights = np.ones(3, dtype=np.float32)
        tracklet_ids: List[int] = []
        features_list: List[np.ndarray] = []

        for tid, prof in self.tracklets.items():
            agg_lab = prof.get_aggregate_lab()
            if agg_lab is not None and len(prof.samples) >= self.min_samples_per_track:
                tracklet_ids.append(tid)
                features_list.append(agg_lab)

        if len(features_list) < 2:
            # Fallback if insufficient tracklets exist
            self.team_centroids_lab = np.array(
                [[150.0, 128.0, 100.0], [50.0, 128.0, 160.0]], dtype=np.float32
            )
            self.is_fitted = True
            return {
                "success": False,
                "reason": "insufficient_tracklets",
                "tracklet_count": len(features_list),
            }

        data = np.array(features_list, dtype=np.float32)

        # Backlighting can split red/white stripes and yellow shirts by
        # brightness alone. Use colour only when it separates two sizeable
        # groups much more clearly. Retain luminance for black/white kits.
        centroids, _, _ = run_kmeans_pp(data, k=2, n_init=15)
        original_chroma = np.linalg.norm(centroids[0, 1:] - centroids[1, 1:])
        if len(data) >= 8:
            weights = np.array([.2, 1, 1], dtype=np.float32)
            alternative, labels, _ = run_kmeans_pp(data * weights, k=2, n_init=15)
            separation = np.linalg.norm(alternative[0, 1:] - alternative[1, 1:])
            support = np.bincount(labels, minlength=2)
            if separation > max(20, 1.5 * original_chroma) and support.min() >= len(data) * .2:
                self._lab_weights = weights
                centroids = alternative / weights

        min_dists = np.linalg.norm(
            (data[:, None, :] - centroids) * self._lab_weights, axis=2
        ).min(axis=1)

        # Detect potential Goalkeeper / Referee outliers
        # (far from both centroids by more than outlier_cluster_threshold_de)
        is_outlier = min_dists > self.outlier_cluster_threshold_de
        outlier_indices = np.where(is_outlier)[0]

        # Re-fit centroids using inliers only if enough inliers remain
        inlier_indices = np.where(~is_outlier)[0]
        if len(inlier_indices) >= 2:
            inlier_data = data[inlier_indices]
            centroids, _, _ = run_kmeans_pp(inlier_data * self._lab_weights, k=2, n_init=15)
            centroids /= self._lab_weights

        self.team_centroids_lab = centroids

        # Order centroids deterministically by L* (Lightness)
        if self.team_centroids_lab[0, 0] > self.team_centroids_lab[1, 0]:
            # Centroid 0 is lighter team, Centroid 1 is darker team
            c1_lab, c2_lab = self.team_centroids_lab[0], self.team_centroids_lab[1]
        else:
            c1_lab, c2_lab = self.team_centroids_lab[1], self.team_centroids_lab[0]
            self.team_centroids_lab = np.vstack([c1_lab, c2_lab])

        self.team_colors_hex = {
            "team_1": lab_to_hex(self.team_centroids_lab[0]),
            "team_2": lab_to_hex(self.team_centroids_lab[1]),
        }

        # Assign all observed tracklets
        for idx, tid in enumerate(tracklet_ids):
            lab = data[idx]
            d1 = float(np.linalg.norm((lab - self.team_centroids_lab[0]) * self._lab_weights))
            d2 = float(np.linalg.norm((lab - self.team_centroids_lab[1]) * self._lab_weights))

            # Outlier classification: Goalkeeper vs Referee
            is_gk_or_ref = idx in outlier_indices
            is_gk = False
            is_ref = False

            if is_gk_or_ref:
                # Neutral dark colors (low saturation, dark L) typically denote referee
                sat = math.sqrt((lab[1] - 128.0) ** 2 + (lab[2] - 128.0) ** 2)
                if lab[0] < 80.0 and sat < 20.0:
                    is_ref = True
                else:
                    is_gk = True

            # Team determination based on minimum perceptual distance
            team_id = 1 if d1 <= d2 else 2
            tot_d = max(1e-4, d1 + d2)
            # Soft confidence score
            conf = float(abs(d2 - d1) / tot_d)
            # Bound confidence between 0.50 and 1.00
            confidence = 0.50 + 0.50 * conf

            self.team_assignments[tid] = {
                "team_id": team_id,
                "confidence": round(confidence, 3),
                "is_goalkeeper": is_gk,
                "is_referee": is_ref,
                "color_lab": [round(float(v), 2) for v in lab],
                "color_hex": lab_to_hex(lab),
                "sample_count": len(self.tracklets[tid].samples),
                "fallback": False,
            }

        self.is_fitted = True
        inter_team_distance = delta_e_cie76(self.team_centroids_lab[0], self.team_centroids_lab[1])

        return {
            "success": True,
            "total_tracklets": len(tracklet_ids),
            "outliers_detected": len(outlier_indices),
            "inter_team_delta_e": round(inter_team_distance, 2),
            "lightness_weight": round(float(self._lab_weights[0]), 2),
            "team_1_hex": self.team_colors_hex["team_1"],
            "team_2_hex": self.team_colors_hex["team_2"],
        }

    def predict(
        self,
        track_id: int,
        spatial_history: Optional[List[Tuple[float, float]]] = None,
    ) -> Dict[str, Any]:
        """
        Get team assignment for a tracklet. If unobserved or lacking samples,
        uses spatial-temporal continuity rather than a hardcoded default.
        """
        if track_id in self.team_assignments:
            return self.team_assignments[track_id]

        if not self.is_fitted:
            self.fit()

        profile = self.tracklets.get(track_id)
        if profile is not None:
            agg_lab = profile.get_aggregate_lab()
            if agg_lab is not None and self.team_centroids_lab is not None:
                d1 = float(np.linalg.norm((agg_lab - self.team_centroids_lab[0]) * self._lab_weights))
                d2 = float(np.linalg.norm((agg_lab - self.team_centroids_lab[1]) * self._lab_weights))
                team_id = 1 if d1 <= d2 else 2
                tot_d = max(1e-4, d1 + d2)
                confidence = round(0.50 + 0.50 * (abs(d2 - d1) / tot_d), 3)
                assignment = {
                    "team_id": team_id,
                    "confidence": confidence,
                    "is_goalkeeper": False,
                    "is_referee": False,
                    "color_lab": [round(float(v), 2) for v in agg_lab],
                    "color_hex": lab_to_hex(agg_lab),
                    "sample_count": len(profile.samples),
                    "fallback": False,
                }
                self.team_assignments[track_id] = assignment
                return assignment

        # Spatial-temporal nearest-neighbor fallback among assigned tracklets
        if profile is not None and profile.last_centroid is not None:
            best_neighbor_dist = float("inf")
            best_neighbor_team = 1
            for other_id, other_prof in self.tracklets.items():
                if other_id == track_id or other_id not in self.team_assignments:
                    continue
                if other_prof.last_centroid is None:
                    continue
                # Time gap penalty: only consider tracklets within 60 frames
                frame_gap = abs(profile.last_frame_idx - other_prof.last_frame_idx)
                if frame_gap > 60:
                    continue
                dx = profile.last_centroid[0] - other_prof.last_centroid[0]
                dy = profile.last_centroid[1] - other_prof.last_centroid[1]
                spatial_dist = math.hypot(dx, dy)
                if spatial_dist < best_neighbor_dist and spatial_dist < 150.0:  # within 150 pixels
                    best_neighbor_dist = spatial_dist
                    best_neighbor_team = self.team_assignments[other_id]["team_id"]

            if best_neighbor_dist < float("inf"):
                assignment = {
                    "team_id": best_neighbor_team,
                    "confidence": 0.40,
                    "is_goalkeeper": False,
                    "is_referee": False,
                    "color_lab": [],
                    "color_hex": self.team_colors_hex.get(f"team_{best_neighbor_team}", "#ffffff"),
                    "sample_count": 0,
                    "fallback": True,
                    "fallback_mode": "spatial_neighbor",
                }
                self.team_assignments[track_id] = assignment
                return assignment

        # Final fallback: explicit unassigned confidence 0.0
        assignment = {
            "team_id": 0,
            "confidence": 0.0,
            "is_goalkeeper": False,
            "is_referee": False,
            "color_lab": [],
            "color_hex": "#888888",
            "sample_count": 0,
            "fallback": True,
            "fallback_mode": "unobserved_zero_confidence",
        }
        self.team_assignments[track_id] = assignment
        return assignment
