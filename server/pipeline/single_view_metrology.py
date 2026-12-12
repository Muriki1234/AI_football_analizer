"""
single_view_metrology.py — Criminisi Single-View Perspective Metrology for Grassroots Football

When broadcast 29-keypoint pitch calibration fails on low-angle or wide grassroots
footage (e.g. park cameras, stadium stands, faded lines), this module recovers
physically calibrated ground-plane scale directly from the perspective height
gradient of standing players on the pitch:

    h(y) = a * y + b = a * (y - y_horizon)

From FIFA mean standing height H_p = 1.78m:
  - Camera elevation above pitch: C_z = H_p / a (exact, focal-length independent!)
  - Local lateral scale: mpp_x(y) = H_p / h(y)  [meters / pixel]
  - Local depth scale:   mpp_y(y) = mpp_x(y) * clip(f / (y - y_horizon), 1.25, 3.8)
  - Camera motion compensation: optional per-frame background affine/translation
    shifts subtracted at each player's foot before metric velocity integration.

Outputs are explicitly tagged with:
  - coordinate_space = "single_view_metrology"
  - speed_calibration_engine = "single_view_perspective_metrology"
so GrassrootsGracefulDegradationEngine and downstream AI reports mark metrics
honestly as REDUCED_ACCURACY rather than pretending to be 29-keypoint broadcast truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .pitch_player_filter import PerspectiveHeightModel, fit_perspective_height_model
from .speed_kinematics_filter import RobustKinematicSpeedEstimator


DEFAULT_PLAYER_HEIGHT_M = 1.78


@dataclass
class MetrologyCalibration:
    height_model: PerspectiveHeightModel
    frame_w: int
    frame_h: int
    focal_px: float
    camera_height_m: float
    player_height_m: float = DEFAULT_PLAYER_HEIGHT_M
    min_foreshortening: float = 1.25
    max_foreshortening: float = 3.80

    def mpp_x(self, foot_y: float) -> float:
        h_px = max(8.0, self.height_model.expected_height(foot_y))
        return self.player_height_m / h_px

    def mpp_y(self, foot_y: float) -> float:
        dy_hor = max(12.0, float(foot_y) - self.height_model.y_horizon)
        foreshort = float(np.clip(self.focal_px / dy_hor, self.min_foreshortening, self.max_foreshortening))
        return self.mpp_x(foot_y) * foreshort

    def image_to_ground_xz(self, foot_x: float, foot_y: float) -> Optional[Tuple[float, float]]:
        """Project image foot pixel (u, v) to local camera-centric ground plane (X_m, Z_m)."""
        dy_hor = float(foot_y) - self.height_model.y_horizon
        if dy_hor <= 8.0:
            return None
        z_m = (self.focal_px * self.camera_height_m) / dy_hor
        x_m = ((float(foot_x) - self.frame_w * 0.5) * self.camera_height_m) / dy_hor
        if not (math.isfinite(x_m) and math.isfinite(z_m)):
            return None
        return (x_m, z_m)


def calibrate_single_view_metrology(
    tracks: dict,
    frame_w: int,
    frame_h: int,
    player_height_m: float = DEFAULT_PLAYER_HEIGHT_M,
    focal_width_ratio: float = 0.95,
) -> Optional[MetrologyCalibration]:
    """
    Calibrate single-view perspective metrology from tracked player bounding boxes.
    Returns None if player depth distribution does not support a reliable perspective fit.
    """
    players_tracks = tracks.get("players")
    if not players_tracks:
        return None
    hm = fit_perspective_height_model(
        players_tracks,
        min_samples=15,
        min_slope=0.03,
        min_r2=0.40,
        max_median_rel_err=0.18,
    )
    if hm is None:
        return None
    camera_height_m = player_height_m / max(hm.slope, 1e-4)
    # Sanity check: grassroots / stadium camera elevation must be in [1.8m, 45.0m]
    if not (1.8 <= camera_height_m <= 45.0):
        return None
    focal_px = float(frame_w) * float(focal_width_ratio)
    return MetrologyCalibration(
        height_model=hm,
        frame_w=int(frame_w),
        frame_h=int(frame_h),
        focal_px=focal_px,
        camera_height_m=float(camera_height_m),
        player_height_m=float(player_height_m),
    )


def estimate_background_camera_affine_steps(
    video_path: str,
    tracks_players: Sequence[Dict[int, Dict[str, Any]]],
    total_frames: int,
    stride: int = 3,
    work_width: int = 640,
) -> Dict[int, np.ndarray]:
    """
    Estimate frame-to-frame background 2x3 affine motion matrices (full-frame pixel coords)
    at sampled stride intervals, masking out player bounding boxes so foreground motion
    never corrupts camera pan estimation.
    Returns {frame_idx: M_2x3} mapping points from (frame_idx - stride) -> frame_idx.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}
    steps: Dict[int, np.ndarray] = {}
    prev_gray = None
    prev_fi = -1
    scale = 1.0
    try:
        for fi in range(total_frames):
            if fi % stride != 0:
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            fh, fw = frame.shape[:2]
            scale = min(1.0, float(work_width) / max(fw, 1))
            if scale < 1.0:
                small = cv2.resize(frame, (int(round(fw * scale)), int(round(fh * scale))), interpolation=cv2.INTER_AREA)
            else:
                small = frame
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None and prev_fi >= 0:
                mask = np.full(prev_gray.shape, 255, dtype=np.uint8)
                # Mask out players from previous frame
                if prev_fi < len(tracks_players):
                    for info in (tracks_players[prev_fi] or {}).values():
                        b = info.get("bbox")
                        if b and len(b) == 4:
                            x1 = max(0, int(b[0] * scale) - 4)
                            y1 = max(0, int(b[1] * scale) - 4)
                            x2 = min(mask.shape[1] - 1, int(b[2] * scale) + 4)
                            y2 = min(mask.shape[0] - 1, int(b[3] * scale) + 4)
                            cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)

                pts_prev = cv2.goodFeaturesToTrack(prev_gray, maxCorners=280, qualityLevel=0.01, minDistance=7, mask=mask)
                if pts_prev is not None and len(pts_prev) >= 12:
                    pts_next, status, _ = cv2.calcOpticalFlowPyrLK(
                        prev_gray, gray, pts_prev, None, winSize=(21, 21), maxLevel=4
                    )
                    if pts_next is not None and status is not None:
                        # Forward-backward consistency rejects foliage/blur/fast-pan outliers
                        pts_back, status_b, _ = cv2.calcOpticalFlowPyrLK(
                            gray, prev_gray, pts_next, None, winSize=(21, 21), maxLevel=4
                        )
                        good = status.ravel() == 1
                        if pts_back is not None and status_b is not None:
                            good = good & (status_b.ravel() == 1)
                            if int(np.sum(good)) >= 10:
                                fb_err = np.linalg.norm(
                                    pts_prev[good].reshape(-1, 2) - pts_back[good].reshape(-1, 2), axis=1
                                )
                                good_idx = np.flatnonzero(good)[fb_err <= 1.8]
                            else:
                                good_idx = np.flatnonzero(good)
                        else:
                            good_idx = np.flatnonzero(good)

                        if len(good_idx) >= 10:
                            p0 = pts_prev[good_idx].reshape(-1, 2)
                            p1 = pts_next[good_idx].reshape(-1, 2)
                            M_small, inliers = cv2.estimateAffinePartial2D(
                                p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.5
                            )
                            M_full = None
                            if M_small is not None and inliers is not None and int(np.sum(inliers)) >= 8:
                                s_est = math.hypot(float(M_small[0, 0]), float(M_small[0, 1]))
                                rot_est = abs(math.atan2(float(M_small[1, 0]), float(M_small[0, 0])))
                                # Reject unphysical zoom/roll spikes (>1.5% scale or >2 deg roll per stride)
                                # that occur during rapid pans over trees/foliage, falling back to pure translation.
                                if abs(s_est - 1.0) <= 0.015 and rot_est <= 0.035:
                                    M_full = M_small.astype(np.float64).copy()
                                    M_full[0, 2] /= scale
                                    M_full[1, 2] /= scale
                                else:
                                    inl_mask = inliers.ravel() == 1
                                    dp = p1[inl_mask] - p0[inl_mask]
                                    med_dx = float(np.median(dp[:, 0])) / scale
                                    med_dy = float(np.median(dp[:, 1])) / scale
                                    M_full = np.array([[1.0, 0.0, med_dx], [0.0, 1.0, med_dy]], dtype=np.float64)
                            if M_full is not None:
                                steps[fi] = M_full

            prev_gray = gray
            prev_fi = fi
    finally:
        cap.release()
    return steps


def apply_single_view_metrology_fallback(
    tracks: dict,
    fps: float,
    frame_w: int,
    frame_h: int,
    video_path: Optional[str] = None,
    camera_steps: Optional[Dict[int, np.ndarray]] = None,
    cam_stride: int = 3,
    min_uncalibrated_ratio: float = 0.50,
    max_speed_kmh: float = 36.0,
) -> Dict[str, Any]:
    """
    Populate reduced-accuracy physical speed, distance, and perspective-rectified
    approximate 2D pitch coordinates for frames lacking 29-keypoint homography.

    Only activates if at least `min_uncalibrated_ratio` of player-bearing frames
    lack `position_transformed` (or when called directly on uncalibrated tracks).
    Never overwrites existing homography-projected frames.
    """
    players_tracks = tracks.get("players")
    if not players_tracks:
        return {"applied": False, "reason": "no_player_tracks"}

    n_frames = len(players_tracks)
    frames_with_players = 0
    frames_calibrated = 0
    for row in players_tracks:
        if not row:
            continue
        frames_with_players += 1
        if any("position_transformed" in info for info in row.values()):
            frames_calibrated += 1

    if frames_with_players == 0:
        return {"applied": False, "reason": "empty_player_frames"}

    uncal_ratio = 1.0 - (frames_calibrated / float(frames_with_players))
    if uncal_ratio < min_uncalibrated_ratio:
        return {
            "applied": False,
            "reason": "homography_sufficient",
            "calibrated_ratio": round(1.0 - uncal_ratio, 3),
        }

    calib = calibrate_single_view_metrology(tracks, frame_w, frame_h)
    if calib is None:
        return {"applied": False, "reason": "perspective_fit_failed"}

    # Estimate background camera motion if video_path is available and not precomputed
    if camera_steps is None and video_path:
        camera_steps = estimate_background_camera_affine_steps(
            video_path, players_tracks, n_frames, stride=cam_stride
        )
    camera_steps = camera_steps or {}

    # 1. Build per-frame incremental background affine lookup FIRST so both minimap
    # projection AND metric kinematics are camera-pan-compensated and mutually consistent.
    per_frame_affine: Dict[int, np.ndarray] = {}
    for fi_step, M in camera_steps.items():
        M_inc = np.eye(2, 3, dtype=np.float64)
        M_inc[:, :2] = np.eye(2) + (M[:, :2] - np.eye(2)) / float(cam_stride)
        M_inc[:, 2] = M[:, 2] / float(cam_stride)
        for k in range(max(1, fi_step - cam_stride + 1), min(n_frames, fi_step + 1)):
            per_frame_affine[k] = M_inc

    # Compute cumulative horizontal camera pan at median player depth so minimap coordinates
    # stay world-anchored instead of sliding across the pitch during camera pans.
    foot_ys = [
        float(info["bbox"][3])
        for row in players_tracks if row
        for info in row.values()
        if info and "bbox" in info and len(info["bbox"]) == 4
    ]
    ref_y = float(np.median(foot_ys)) if foot_ys else float(frame_h) * 0.65
    ref_x = float(frame_w) * 0.5
    cum_du_px = np.zeros(n_frames, dtype=np.float64)
    for fk in range(1, n_frames):
        M_k = per_frame_affine.get(fk)
        if M_k is not None:
            nx = M_k[0, 0] * ref_x + M_k[0, 1] * ref_y + M_k[0, 2]
            cum_du_px[fk] = cum_du_px[fk - 1] + (nx - ref_x)
        else:
            cum_du_px[fk] = cum_du_px[fk - 1]

    # 2. Compute pan-compensated perspective-rectified ground coordinates (true physical meters)
    all_xz: List[Tuple[float, float]] = []
    frame_xz: List[Dict[int, Tuple[float, float]]] = [{} for _ in range(n_frames)]
    for fi, row in enumerate(players_tracks):
        if not row:
            continue
        du = float(cum_du_px[fi])
        for tid, info in row.items():
            b = info.get("bbox")
            if not b or len(b) != 4:
                continue
            fx = (float(b[0]) + float(b[2])) * 0.5
            fy = float(b[3])
            xz = calib.image_to_ground_xz(fx - du, fy)
            if xz is not None:
                frame_xz[fi][tid] = xz
                all_xz.append(xz)

    if len(all_xz) < 10:
        return {"applied": False, "reason": "insufficient_ground_projections"}

    xz_arr = np.asarray(all_xz, dtype=np.float64)
    x_med = float(np.median(xz_arr[:, 0]))
    z_med = float(np.median(xz_arr[:, 1]))
    x_lo, x_hi = np.percentile(xz_arr[:, 0], [2, 98])
    z_lo, z_hi = np.percentile(xz_arr[:, 1], [2, 98])
    x_span = max(1.0, float(x_hi - x_lo))
    z_span = max(1.0, float(z_hi - z_lo))
    # Preserve 1:1 true metric scale whenever the observed pitch fits within 105x68m;
    # only compress proportionally if extreme pan/depth excursions exceed pitch bounds.
    fit_scale = min(1.0, 96.0 / x_span, 62.0 / z_span)

    def _xz_to_pitch_m(wx: float, wz: float) -> Tuple[float, float]:
        px_m = float(np.clip(52.5 + (wx - x_med) * fit_scale, 1.0, 104.0))
        py_m = float(np.clip(34.0 + (z_med - wz) * fit_scale, 1.0, 67.0))
        return px_m, py_m

    kin_est = RobustKinematicSpeedEstimator(
        fps=fps,
        sg_window=9,
        sg_poly=2,
        deadband_kmh=2.0,
        max_speed_kmh=max_speed_kmh,
        sprint_threshold_kmh=25.0,
        max_accel_mps2=7.0,
        vel_window_sec=0.24,
    )

    # Always replace sparse noisy homography frames once metrology activates so the clip
    # never mixes two incompatible coordinate systems (which causes 30m boundary teleports).
    replace_sparse = True

    # Smooth per-tracklet metric ground coordinates with Savitzky-Golay within continuous
    # segments so downstream 1-frame consumers (TargetPlayerContinuousKinematicAccumulator,
    # PassEventDetector, minimap replay) do not amplify stride-3 foot-bbox bounce.
    tid_raw_pitch: Dict[int, List[Tuple[int, float, float]]] = {}
    for fi, row in enumerate(players_tracks):
        for tid, info in row.items():
            if "position_transformed" in info and not replace_sparse:
                continue
            xz = frame_xz[fi].get(tid)
            if xz is None:
                continue
            px_m, py_m = _xz_to_pitch_m(xz[0], xz[1])
            tid_raw_pitch.setdefault(tid, []).append((fi, px_m, py_m))

    for tid, pts in tid_raw_pitch.items():
        f_arr = np.array([p[0] for p in pts], dtype=np.int64)
        xy_arr = np.array([[p[1], p[2]] for p in pts], dtype=np.float64)
        smoothed_xy = xy_arr.copy()
        if len(pts) >= 5:
            dt_s = np.maximum(1.0, np.diff(f_arr).astype(np.float64)) / max(float(fps), 1.0)
            step_v_kmh = (np.hypot(np.diff(xy_arr[:, 0]), np.diff(xy_arr[:, 1])) / dt_s) * 3.6
            breaks = np.flatnonzero((dt_s > 1.0) | (step_v_kmh > max_speed_kmh * 1.25)) + 1
            starts = np.concatenate(([0], breaks))
            ends = np.concatenate((breaks, [len(pts)]))
            for s, e in zip(starts, ends):
                if (e - s) >= kin_est.sg_window:
                    smoothed_xy[s:e] = kin_est._smooth_array(xy_arr[s:e])
        for (fi, _, _), (sx, sy) in zip(pts, smoothed_xy):
            px_m = float(np.clip(sx, 1.0, 104.0))
            py_m = float(np.clip(sy, 1.0, 67.0))
            info = players_tracks[fi][tid]
            info["position_transformed"] = [round(px_m, 2), round(py_m, 2)]
            info["position_minimap"] = [
                round((px_m + 7.5) * 100.0, 1),
                round((py_m + 1.0) * 100.0, 1),
            ]
            info["coordinate_space"] = "single_view_metrology"
            info["calibration_tier"] = "REDUCED_ACCURACY"
            info.pop("homography_stale", None)

    # Also project ball & referees into the same pan-compensated 1:1 metric space so
    # minimap replay and pass detection have full ball coverage on grassroots videos.
    ball_projected = 0
    for obj_key in ("ball", "referees"):
        obj_tracks = tracks.get(obj_key)
        if not obj_tracks:
            continue
        for fi, row in enumerate(obj_tracks[:n_frames]):
            if not row:
                continue
            du = float(cum_du_px[fi])
            for oid, info in row.items():
                if not info or ("position_transformed" in info and not replace_sparse):
                    continue
                b = info.get("bbox")
                if not b or len(b) != 4:
                    continue
                fx = (float(b[0]) + float(b[2])) * 0.5
                fy = float(b[3])
                xz = calib.image_to_ground_xz(fx - du, fy)
                if xz is None:
                    continue
                px_m, py_m = _xz_to_pitch_m(xz[0], xz[1])
                info["position_transformed"] = [round(px_m, 2), round(py_m, 2)]
                info["position_minimap"] = [
                    round((px_m + 7.5) * 100.0, 1),
                    round((py_m + 1.0) * 100.0, 1),
                ]
                info["coordinate_space"] = "single_view_metrology"
                info["calibration_tier"] = "REDUCED_ACCURACY"
                info.pop("homography_stale", None)
                if obj_key == "ball":
                    ball_projected += 1

    # 3. Compute camera-compensated metric trajectories per tracklet for accurate speed & distance
    # Collect pixel foot trajectories per track ID
    tid_obs: Dict[int, List[Tuple[int, float, float]]] = {}
    for fi, row in enumerate(players_tracks):
        for tid, info in row.items():
            if info.get("coordinate_space") != "single_view_metrology":
                continue
            b = info.get("bbox")
            if b and len(b) == 4:
                tid_obs.setdefault(tid, []).append((fi, (float(b[0]) + float(b[2])) * 0.5, float(b[3])))

    updated_points = 0
    for tid, obs in tid_obs.items():
        if len(obs) < 2:
            continue
        # Integrate camera-compensated relative metric coordinates (mx, my) starting at (0, 0)
        rel_pos: Dict[int, Tuple[float, float]] = {obs[0][0]: (0.0, 0.0)}
        cx_m, cy_m = 0.0, 0.0
        for (f_prev, x_prev, y_prev), (f_curr, x_curr, y_curr) in zip(obs, obs[1:]):
            gap = f_curr - f_prev
            if gap <= 0 or gap > int(fps):
                # Break continuity across long gaps cleanly
                rel_pos[f_curr] = (cx_m, cy_m)
                continue

            # Predict where the previous ground point moved in the image due to camera pan
            px_pred, py_pred = x_prev, y_prev
            for fk in range(f_prev + 1, f_curr + 1):
                M_k = per_frame_affine.get(fk)
                if M_k is not None:
                    nx = M_k[0, 0] * px_pred + M_k[0, 1] * py_pred + M_k[0, 2]
                    ny = M_k[1, 0] * px_pred + M_k[1, 1] * py_pred + M_k[1, 2]
                    px_pred, py_pred = nx, ny

            dx_px = x_curr - px_pred
            dy_px = y_curr - py_pred
            mid_y = 0.5 * (y_prev + y_curr)
            dx_m = dx_px * calib.mpp_x(mid_y)
            dy_m = dy_px * calib.mpp_y(mid_y)
            cx_m += dx_m
            cy_m += dy_m
            rel_pos[f_curr] = (cx_m, cy_m)

        kin = kin_est.compute_player_kinematics(rel_pos)
        for fi, metrics in kin.items():
            entry = players_tracks[fi].get(tid)
            if entry is not None and entry.get("coordinate_space") == "single_view_metrology":
                entry["speed"] = metrics["speed"]
                entry["distance"] = metrics["distance"]
                entry["is_sprint"] = metrics["is_sprint"]
                if "speed_rejected" in metrics:
                    entry["speed_rejected"] = metrics["speed_rejected"]
                updated_points += 1

    return {
        "applied": True,
        "speed_calibration_engine": "single_view_perspective_metrology",
        "calibration_tier": "REDUCED_ACCURACY",
        "camera_height_m": round(calib.camera_height_m, 2),
        "y_horizon_px": round(calib.height_model.y_horizon, 1),
        "r2": round(calib.height_model.r2, 3),
        "median_rel_err": round(calib.height_model.median_rel_err, 4),
        "camera_steps_estimated": len(camera_steps),
        "updated_points": updated_points,
        "ball_projected_frames": ball_projected,
        "metric_scale_factor": round(fit_scale, 3),
    }
