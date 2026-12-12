"""
pitch_player_filter.py — Grassroots Off-Pitch Spectator & Artifact Filter

Removes non-playing detections (sideline spectators, behind-adboard warm-up subs,
distant bystanders above the horizon, and non-human horizontal blobs like kit bags)
while strictly preserving on-pitch players (including stationary goalkeepers) and
keeping referees isolated in tracks["referees"].

Stages (each conservative and grounded in pitch geometry):
  1. Geometry sanity: rejects extreme horizontal blobs (w/h > 1.35) and micro-boxes.
  2. Homography bounds gate: when ViewTransformer emitted raw_pitch_position,
     removes detections clearly outside the playing pitch + 3.0m run-off.
  3. Perspective height-vs-Y regression (h(y) = a*y + b via robust Huber IRLS):
     removes bystanders above the pitch horizon and extreme height outliers.
  4. Grassroots turf & sideline spectator cluster gate: using already-sampled frames,
     removes tracklets standing off green turf (running tracks, dirt, stands) or
     forming stationary civilian clusters along the field edge, while protecting
     isolated goalkeepers surrounded by pitch turf.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class PerspectiveHeightModel:
    slope: float
    intercept: float
    y_horizon: float
    r2: float
    median_rel_err: float
    sample_count: int

    def expected_height(self, foot_y: float) -> float:
        return self.slope * float(foot_y) + self.intercept


def fit_perspective_height_model(
    tracks_players: Sequence[Dict[int, Dict[str, Any]]],
    min_samples: int = 20,
    min_slope: float = 0.03,
    min_r2: float = 0.40,
    max_median_rel_err: float = 0.18,
) -> Optional[PerspectiveHeightModel]:
    """
    Fit robust Huber IRLS linear regression h(y) = a * y + b across standing player boxes.
    Returns None when the camera view has insufficient perspective depth spread or fit quality.
    """
    ys: List[float] = []
    hs: List[float] = []
    n_frames = len(tracks_players)
    if n_frames == 0:
        return None

    step = max(1, n_frames // 60)
    for fi in range(0, n_frames, step):
        row = tracks_players[fi]
        if not row:
            continue
        for info in row.values():
            if not info or "bbox" not in info:
                continue
            b = info["bbox"]
            if len(b) != 4:
                continue
            bw = float(b[2] - b[0])
            bh = float(b[3] - b[1])
            if bw <= 0.0 or bh <= 10.0:
                continue
            # Only use plausible standing human boxes for regression fitting
            if bh > bw * 1.10:
                ys.append(float(b[3]))
                hs.append(bh)

    if len(ys) < min_samples:
        return None

    y_arr = np.asarray(ys, dtype=np.float64)
    h_arr = np.asarray(hs, dtype=np.float64)
    if float(np.ptp(y_arr)) < 30.0:
        return None

    # Deterministic 2-point RANSAC + Tukey biweight polish (0-weight immunity to leverage outliers)
    rng = np.random.default_rng(42)
    n_pts = len(y_arr)
    best_inliers = None
    best_score = -1.0
    best_beta = np.zeros(2, dtype=np.float64)

    n_trials = min(200, n_pts * (n_pts - 1) // 2)
    for _ in range(n_trials):
        i, j = rng.choice(n_pts, size=2, replace=False)
        dy = y_arr[j] - y_arr[i]
        if abs(dy) < 25.0:
            continue
        s_cand = (h_arr[j] - h_arr[i]) / dy
        if s_cand < min_slope or s_cand > 2.0:
            continue
        b_cand = h_arr[i] - s_cand * y_arr[i]
        pred_c = s_cand * y_arr + b_cand
        # Relative error threshold (18% of predicted height, min 5px)
        tol = np.maximum(5.0, 0.18 * np.maximum(pred_c, 10.0))
        err = np.abs(h_arr - pred_c)
        inl = (pred_c > 5.0) & (err <= tol)
        cnt = int(np.sum(inl))
        if cnt < min_samples:
            continue
        # Score by inlier count minus normalized residual error
        score = float(cnt) - float(np.mean(err[inl] / tol[inl]))
        if score > best_score:
            best_score = score
            best_inliers = inl
            best_beta = np.array([s_cand, b_cand], dtype=np.float64)

    if best_inliers is None or int(np.sum(best_inliers)) < min_samples:
        return None

    # Refit OLS on RANSAC inliers, then 5 Tukey biweight IRLS iterations (exact 0 weight for |r|>c)
    X_all = np.column_stack((y_arr, np.ones_like(y_arr)))
    in_mask = best_inliers.copy()
    beta = best_beta
    for _ in range(5):
        if int(np.sum(in_mask)) < min_samples:
            break
        Xi = X_all[in_mask]
        hi = h_arr[in_mask]
        lhs = Xi.T @ Xi
        if abs(np.linalg.det(lhs)) < 1e-12:
            break
        beta = np.linalg.solve(lhs, Xi.T @ hi)
        resid = np.abs(h_arr - (X_all @ beta))
        mad = float(np.median(resid[in_mask]))
        scale_r = max(2.0, 1.4826 * mad)
        # Tukey cutoff at 4.685 * scale (also bounded by 25% of predicted height)
        pred_cur = X_all @ beta
        cutoff = np.maximum(4.685 * scale_r, 0.20 * np.maximum(pred_cur, 10.0))
        in_mask = (pred_cur > 5.0) & (resid <= cutoff)

    slope, intercept = float(beta[0]), float(beta[1])
    if slope < min_slope:
        return None

    pred = slope * y_arr + intercept
    inliers = (pred > 5.0) & (np.abs(h_arr - pred) <= np.maximum(5.0, 0.28 * np.maximum(pred, 10.0)))
    if int(np.sum(inliers)) < min_samples:
        return None

    rel_err = np.abs(h_arr[inliers] - pred[inliers]) / pred[inliers]
    median_rel_err = float(np.median(rel_err))

    h_in = h_arr[inliers]
    p_in = pred[inliers]
    ss_tot = float(np.sum((h_in - np.mean(h_in)) ** 2))
    ss_res = float(np.sum((h_in - p_in) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-6))

    if r2 < min_r2 or median_rel_err > max_median_rel_err:
        return None

    y_horizon = -intercept / slope
    return PerspectiveHeightModel(
        slope=slope,
        intercept=intercept,
        y_horizon=float(y_horizon),
        r2=float(r2),
        median_rel_err=median_rel_err,
        sample_count=int(np.sum(inliers)),
    )


def _green_turf_mask_patch(patch_bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of green football pitch turf pixels in a BGR image patch."""
    if patch_bgr.size == 0:
        return np.zeros((0, 0), dtype=bool)
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    hsv_green = (
        (hsv[:, :, 0] >= 24) & (hsv[:, :, 0] <= 94)
        & (hsv[:, :, 1] >= 28) & (hsv[:, :, 2] >= 25)
    )
    b = patch_bgr[:, :, 0].astype(np.int16)
    g = patch_bgr[:, :, 1].astype(np.int16)
    r = patch_bgr[:, :, 2].astype(np.int16)
    rgb_green = (g - r >= 2) & (g - b >= 12) & (g >= 40)
    return hsv_green | rgb_green


def _sample_foot_turf_support(
    frame_bgr: np.ndarray,
    bbox: Sequence[float],
) -> Tuple[float, float, float]:
    """
    Returns (foot_grass_ratio, left_grass_ratio, right_grass_ratio) around the player's foot.
    """
    fh, fw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    bh = max(12.0, y2 - y1)
    cx = (x1 + x2) * 0.5
    fy = y2

    def _ratio(xa: float, xb: float, ya: float, yb: float) -> float:
        ix1 = max(0, min(fw - 1, int(round(xa))))
        ix2 = max(ix1 + 1, min(fw, int(round(xb))))
        iy1 = max(0, min(fh - 1, int(round(ya))))
        iy2 = max(iy1 + 1, min(fh, int(round(yb))))
        patch = frame_bgr[iy1:iy2, ix1:ix2]
        if patch.size == 0:
            return 0.0
        return float(np.mean(_green_turf_mask_patch(patch)))

    pad_x = max(8.0, bh * 0.18)
    pad_y_up = max(4.0, bh * 0.08)
    pad_y_dn = max(8.0, bh * 0.14)
    foot_r = _ratio(cx - pad_x, cx + pad_x, fy - pad_y_up, fy + pad_y_dn)

    # Check wider lateral turf support to distinguish isolated goalkeepers from sideline crowds
    side_near = max(12.0, bh * 0.25)
    side_far = max(28.0, bh * 0.85)
    left_r = _ratio(cx - side_far, cx - side_near, fy - pad_y_up, fy + pad_y_dn)
    right_r = _ratio(cx + side_near, cx + side_far, fy - pad_y_up, fy + pad_y_dn)
    return foot_r, left_r, right_r


def filter_off_pitch_players(
    tracks: dict,
    frame_dict: Optional[Dict[int, np.ndarray]] = None,
    frame_w: int = 1920,
    frame_h: int = 1080,
    team_assignments: Optional[Dict[int, int]] = None,
    fps: float = 25.0,
    camera_steps: Optional[Dict[int, np.ndarray]] = None,
    cam_stride: int = 3,
    run_pre_team_stages: bool = True,
    run_cluster_stage: bool = True,
) -> Dict[str, Any]:
    """
    Mutates tracks["players"] in place to remove spectators, off-pitch bystanders,
    and non-human artifacts while leaving tracks["referees"] and on-pitch players intact.
    """
    players_tracks = tracks.get("players")
    if not players_tracks:
        return {"removed_boxes": 0, "removed_tracklets": 0, "removed_track_ids": [], "reasons": {}}

    n_frames = len(players_tracks)
    reasons: Dict[str, int] = {
        "aspect_or_micro_box": 0,
        "homography_off_pitch": 0,
        "perspective_height_outlier": 0,
        "non_turf_tracklet": 0,
        "sideline_spectator_cluster": 0,
    }
    removed_boxes = 0
    removed_tracklets_set = set()
    height_model = None

    if run_pre_team_stages:
        # ── Stage 1: Per-frame non-human geometry sanity & homography off-pitch gate ──
        min_box_h = max(10.0, float(frame_h) * 0.014)
        track_proj_total: Dict[int, int] = {}
        track_proj_off: Dict[int, int] = {}

        for fi in range(n_frames):
            row = players_tracks[fi]
            if not row:
                continue
            to_drop: List[int] = []
            for tid, info in row.items():
                if not info or "bbox" not in info:
                    continue
                b = info["bbox"]
                if len(b) != 4:
                    continue
                bw = float(b[2] - b[0])
                bh = float(b[3] - b[1])
                edge_clipped = (float(b[1]) <= 4.0) or (float(b[3]) >= float(frame_h) - 4.0)
                if bw <= 0.0 or bh < min_box_h or ((not edge_clipped) and (bw / max(bh, 1e-6)) > 1.35):
                    to_drop.append(tid)
                    reasons["aspect_or_micro_box"] += 1
                    continue

                if "on_pitch" in info:
                    track_proj_total[tid] = track_proj_total.get(tid, 0) + 1
                    if not info["on_pitch"]:
                        track_proj_off[tid] = track_proj_off.get(tid, 0) + 1
                        to_drop.append(tid)
                        reasons["homography_off_pitch"] += 1
                        continue

            for tid in to_drop:
                row.pop(tid, None)
                removed_boxes += 1

        # Drop tracklets that spent >= 75% of their projected frames off-pitch
        off_pitch_tids = {
            tid for tid, tot in track_proj_total.items()
            if tot >= 3 and (track_proj_off.get(tid, 0) / tot) >= 0.75
        }
        if off_pitch_tids:
            for fi in range(n_frames):
                row = players_tracks[fi]
                for tid in off_pitch_tids:
                    if tid in row:
                        row.pop(tid, None)
                        removed_boxes += 1
                        reasons["homography_off_pitch"] += 1
            removed_tracklets_set.update(off_pitch_tids)

        # ── Stage 2: Perspective height-vs-Y consistency gate ──
        height_model = fit_perspective_height_model(players_tracks)
        if height_model is not None:
            for fi in range(n_frames):
                row = players_tracks[fi]
                if not row:
                    continue
                to_drop = []
                for tid, info in row.items():
                    if not info or "bbox" not in info:
                        continue
                    # Homography-verified on-pitch players on zoomed broadcast cameras must
                    # never be dropped by a global fixed-zoom height regression.
                    if info.get("on_pitch") is True:
                        continue
                    b = info["bbox"]
                    bh = float(b[3] - b[1])
                    fy = float(b[3])
                    if fy <= height_model.y_horizon + 4.0:
                        to_drop.append(tid)
                        reasons["perspective_height_outlier"] += 1
                        continue
                    edge_clipped = (float(b[1]) <= 4.0) or (float(b[3]) >= float(frame_h) - 4.0)
                    if edge_clipped:
                        continue
                    exp_h = height_model.expected_height(fy)
                    if exp_h > 8.0 and (bh < 0.38 * exp_h or bh > 2.25 * exp_h):
                        to_drop.append(tid)
                        reasons["perspective_height_outlier"] += 1
                for tid in to_drop:
                    row.pop(tid, None)
                    removed_boxes += 1

    # ── Stage 3: Grassroots turf & sideline spectator cluster gate ──
    if frame_dict:
        # Summarize each remaining tracklet's motion, location, and turf support
        tid_frames: Dict[int, List[int]] = {}
        tid_feet: Dict[int, List[Tuple[float, float]]] = {}
        tid_heights: Dict[int, List[float]] = {}
        for fi, row in enumerate(players_tracks):
            if not row:
                continue
            for tid, info in row.items():
                b = info.get("bbox")
                if not b or len(b) != 4:
                    continue
                tid_frames.setdefault(tid, []).append(fi)
                tid_feet.setdefault(tid, []).append(((b[0] + b[2]) * 0.5, float(b[3])))
                tid_heights.setdefault(tid, []).append(float(b[3] - b[1]))

        sample_indices = sorted(frame_dict.keys())
        tid_turf_samples: Dict[int, List[Tuple[float, float, float]]] = {}
        for fi in sample_indices:
            if fi >= n_frames or frame_dict[fi] is None:
                continue
            fr = frame_dict[fi]
            row = players_tracks[fi]
            for tid, info in row.items():
                b = info.get("bbox")
                if b and len(b) == 4:
                    tid_turf_samples.setdefault(tid, []).append(_sample_foot_turf_support(fr, b))

        # Precompute per-frame incremental camera affine steps when camera_steps is supplied
        per_frame_affine: Dict[int, np.ndarray] = {}
        if camera_steps:
            for fi_step, M in camera_steps.items():
                M_inc = np.eye(2, 3, dtype=np.float64)
                M_inc[:, :2] = np.eye(2) + (M[:, :2] - np.eye(2)) / float(cam_stride)
                M_inc[:, 2] = M[:, 2] / float(cam_stride)
                for k in range(max(1, fi_step - cam_stride + 1), min(n_frames, fi_step + 1)):
                    per_frame_affine[k] = M_inc

        # Build tracklet summary profiles
        profiles: Dict[int, Dict[str, Any]] = {}
        for tid, f_list in tid_frames.items():
            feet = np.asarray(tid_feet[tid], dtype=np.float64)
            med_x = float(np.median(feet[:, 0]))
            med_y = float(np.median(feet[:, 1]))
            med_h = float(np.median(tid_heights[tid]))
            span_sec = (f_list[-1] - f_list[0]) / max(float(fps), 1.0)
            net_disp = float(math.hypot(feet[-1, 0] - feet[0, 0], feet[-1, 1] - feet[0, 1]))
            spatial_spread = float(math.hypot(np.ptp(feet[:, 0]), np.ptp(feet[:, 1])))

            # Camera-motion-compensated trajectory excursion (peak-to-peak spread, NOT just
            # net start-to-end displacement, so out-and-back defenders are never misclassified as stationary).
            comp_spread = spatial_spread
            if per_frame_affine and len(f_list) >= 2:
                rel_x, rel_y = 0.0, 0.0
                rel_xs = [0.0]
                rel_ys = [0.0]
                for idx_o in range(len(f_list) - 1):
                    fa, fb = f_list[idx_o], f_list[idx_o + 1]
                    if fb - fa > int(fps):
                        continue
                    px, py = float(feet[idx_o, 0]), float(feet[idx_o, 1])
                    for fk in range(fa + 1, fb + 1):
                        M_k = per_frame_affine.get(fk)
                        if M_k is not None:
                            nx = M_k[0, 0] * px + M_k[0, 1] * py + M_k[0, 2]
                            ny = M_k[1, 0] * px + M_k[1, 1] * py + M_k[1, 2]
                            px, py = nx, ny
                    rel_x += float(feet[idx_o + 1, 0]) - px
                    rel_y += float(feet[idx_o + 1, 1]) - py
                    rel_xs.append(rel_x)
                    rel_ys.append(rel_y)
                comp_spread = float(math.hypot(max(rel_xs) - min(rel_xs), max(rel_ys) - min(rel_ys)))

            turf_list = tid_turf_samples.get(tid)
            if turf_list:
                foot_g = float(np.median([t[0] for t in turf_list]))
                left_g = float(np.median([t[1] for t in turf_list]))
                right_g = float(np.median([t[2] for t in turf_list]))
            else:
                foot_g, left_g, right_g = 1.0, 1.0, 1.0

            edge_dirt_or_stands = (min(left_g, right_g) < 0.18)
            is_bottom_foreground = (med_y > frame_h * 0.82)
            # Symmetric image-border / touchline-border detection (never hardcode one side to 30% of screen)
            is_edge = (
                med_x < frame_w * 0.14
                or med_x > frame_w * 0.86
                or is_bottom_foreground
                or (edge_dirt_or_stands and (med_x < frame_w * 0.28 or med_x > frame_w * 0.72))
            )
            if per_frame_affine:
                is_stationary = (span_sec >= 0.5 and comp_spread < med_h * 0.42) or (
                    span_sec < 0.5 and comp_spread < med_h * 0.25
                )
            else:
                is_stationary = (span_sec >= 0.8 and spatial_spread < med_h * 0.75) or (
                    span_sec < 0.8 and net_disp < med_h * 0.35
                )
            team_id = team_assignments.get(tid, -1) if team_assignments is not None else -1
            profiles[tid] = {
                "med_x": med_x,
                "med_y": med_y,
                "med_h": med_h,
                "span_sec": span_sec,
                "spatial_spread": spatial_spread,
                "comp_spread": comp_spread,
                "foot_g": foot_g,
                "left_g": left_g,
                "right_g": right_g,
                "has_turf_obs": bool(turf_list),
                "edge_dirt_or_stands": edge_dirt_or_stands,
                "is_bottom_foreground": is_bottom_foreground,
                "is_edge": is_edge,
                "is_stationary": is_stationary,
                "team_id": team_id,
            }

        # Identify stationary edge candidates for crowd clustering
        stationary_edge_tids = [
            tid for tid, p in profiles.items()
            if p["is_edge"] and p["is_stationary"]
        ]

        bad_tids: Dict[int, str] = {}
        for tid, p in profiles.items():
            # Sub-rule 3a: Tracklet consistently stands off green turf (dirt, track, bleachers)
            if run_pre_team_stages and p["has_turf_obs"] and p["foot_g"] < 0.10:
                bad_tids[tid] = "non_turf_tracklet"
                continue

            # Sub-rule 3b: Stationary sideline spectator cluster or civilian on non-turf border
            if run_cluster_stage and p["is_edge"] and p["is_stationary"]:
                # Protect real players in corner kicks / free-kick walls wearing a playing team's
                # kit on open green turf away from the bottom foreground spectator rail.
                on_open_pitch_team_player = (
                    p["team_id"] in (1, 2)
                    and p["has_turf_obs"]
                    and p["foot_g"] >= 0.45
                    and p["left_g"] >= 0.40
                    and p["right_g"] >= 0.40
                    and not p["is_bottom_foreground"]
                )
                if on_open_pitch_team_player:
                    continue

                # Count nearby stationary edge neighbors (spectators huddle along touchlines)
                neighbors = 0
                for other_tid in stationary_edge_tids:
                    if other_tid == tid:
                        continue
                    op = profiles[other_tid]
                    d = math.hypot(p["med_x"] - op["med_x"], p["med_y"] - op["med_y"])
                    if d <= max(p["med_h"], op["med_h"]) * 2.0:
                        neighbors += 1

                edge_dirt_or_stands = p["edge_dirt_or_stands"]
                is_non_team_kit = (p["team_id"] == 0)

                # A dense cluster of >= 3 stationary people (self + >= 2 neighbors) along the
                # bottom foreground edge or off-turf/civilian sideline is a spectator crowd;
                # isolated goalkeepers NEVER have >= 2 stationary edge neighbors.
                if neighbors >= 2:
                    bad_tids[tid] = "sideline_spectator_cluster"
                elif neighbors >= 1 and (is_non_team_kit or edge_dirt_or_stands):
                    bad_tids[tid] = "sideline_spectator_cluster"
                elif is_non_team_kit and edge_dirt_or_stands and p["has_turf_obs"]:
                    bad_tids[tid] = "sideline_spectator_cluster"

        if bad_tids:
            for fi in range(n_frames):
                row = players_tracks[fi]
                for tid, reason in bad_tids.items():
                    if tid in row:
                        row.pop(tid, None)
                        removed_boxes += 1
                        reasons[reason] += 1
            removed_tracklets_set.update(bad_tids.keys())

    return {
        "removed_boxes": removed_boxes,
        "removed_tracklets": len(removed_tracklets_set),
        "removed_track_ids": sorted(removed_tracklets_set),
        "reasons": reasons,
        "perspective_height_model": {
            "slope": round(height_model.slope, 5),
            "intercept": round(height_model.intercept, 2),
            "y_horizon": round(height_model.y_horizon, 1),
            "r2": round(height_model.r2, 3),
            "median_rel_err": round(height_model.median_rel_err, 4),
        } if height_model is not None else None,
    }
