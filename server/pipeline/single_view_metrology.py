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


def _stable_view(players, steps, stride, original):
    """Map feet into a shared view and refit height there, without altering image boxes."""
    n = len(players)
    if not steps or stride < 1 or n <= stride:
        return None
    w, h = original.frame_w, original.frame_h
    center = np.array([w / 2, h / 2, 1.0])
    inverse = np.empty((n, 3, 3), dtype=np.float64)
    inverse[0] = np.eye(3)
    last = 0
    for i in range(stride, n, stride):
        if i not in steps:
            return None
        m = np.asarray(steps[i], dtype=float)
        if (
            m.shape != (2, 3)
            or not np.isfinite(m).all()
            or not 0.96 < np.linalg.det(m[:, :2]) < 1.04
        ):
            return None
        if np.linalg.norm(m @ center - center[:2]) > 0.15 * w:
            return None
        current = inverse[last] @ np.linalg.inv(np.vstack([m, [0, 0, 1]]))
        if not 0.4 < current[0, 0] < 2.5 or abs(current[1, 0]) > 0.2:
            return None
        for j in range(1, stride + 1):
            inverse[last + j] = inverse[last] + (current - inverse[last]) * (j / stride)
        last = i
    inverse[last + 1 :] = inverse[last]
    centers = (inverse @ center)[:, :2]
    if np.ptp(centers[:, 0]) > 5 * w or np.ptp(centers[:, 1]) > h:
        return None
    # Use median zoom and camera center to avoid privileging the opening shot.
    scale = 1 / np.median(inverse[:, 0, 0])
    maps = inverse[:, :2, :] * scale
    maps[:, :, 2] += center[:2] - scale * np.median(centers, axis=0)
    sampled = [{} for _ in range(n)]
    for i in range(0, n, max(1, n // 60)):
        for pid, row in players[i].items():
            b = row.get("bbox")
            if not b or len(b) != 4:
                continue
            l, t, r, bottom = b
            x, y = maps[i] @ [(l + r) / 2, bottom, 1]
            factor = maps[i, 0, 0]
            half = (r - l) * 0.5 * factor
            sampled[i][pid] = {
                "bbox": [x - half, y - factor * (bottom - t), x + half, y]
            }
    refit = calibrate_single_view_metrology({"players": sampled}, w, h)
    if (
        refit is None
        or refit.height_model.r2 <= original.height_model.r2
        or refit.height_model.median_rel_err
        >= 0.9 * original.height_model.median_rel_err
    ):
        return None
    return maps, refit


def _project_foot(calib, maps, pan, fi, x, y):
    if maps is None:
        return calib.image_to_ground_xz(x - pan[fi], y)
    u, v = maps[fi] @ [x, y, 1.0]
    return calib.image_to_ground_xz(u, v)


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
    stabilize_view: bool = False,
) -> Dict[str, Any]:
    """
    Populate reduced-accuracy physical speed, distance, and perspective-rectified
    approximate 2D pitch coordinates for frames lacking 29-keypoint homography.

    Only activates if at least `min_uncalibrated_ratio` of player-bearing frames
    lack `position_transformed` (or when called directly on uncalibrated tracks).
    If activated, it replaces sparse projections to keep all objects in the same space.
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

    # Keep speed integration in the original camera frame. Only the pitch
    # projection uses the refitted geometry, shared by every object class.
    stable = _stable_view(players_tracks, camera_steps, cam_stride, calib) if stabilize_view else None
    maps, projection = stable if stable is not None else (None, calib)
    # 2. Compute pan-compensated perspective-rectified ground coordinates (true physical meters)
    all_xz: List[Tuple[float, float]] = []
    frame_xz: List[Dict[int, Tuple[float, float]]] = [{} for _ in range(n_frames)]
    for fi, row in enumerate(players_tracks):
        if not row:
            continue
        for tid, info in row.items():
            b = info.get("bbox")
            if not b or len(b) != 4:
                continue
            fx = (float(b[0]) + float(b[2])) * 0.5
            fy = float(b[3])
            xz = _project_foot(projection, maps, cum_du_px, fi, fx, fy)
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
            for oid, info in row.items():
                if not info or ("position_transformed" in info and not replace_sparse):
                    continue
                b = info.get("bbox")
                if not b or len(b) != 4:
                    continue
                fx = (float(b[0]) + float(b[2])) * 0.5
                fy = float(b[3])
                xz = _project_foot(projection, maps, cum_du_px, fi, fx, fy)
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

    # Stabilize 2D minimap ball coordinates against airborne horizon depth explosions & detector spikes
    try:
        from .ball_trajectory_physics_interpolator import stabilize_pitch_ball_trajectory
        stabilize_pitch_ball_trajectory(tracks, fps=fps)
    except Exception:
        pass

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
        "view_stabilized": maps is not None,
        "projection_r2": round(projection.height_model.r2, 4),
        "_context": {
            "calib": calib,
            "projection": projection,
            "view_maps": maps,
            "per_frame_affine": per_frame_affine,
            "cum_du_px": cum_du_px,
            "x_med": x_med,
            "z_med": z_med,
            "fit_scale": fit_scale,
            "fps": float(fps),
        },
    }


def _median_filter_1d(arr: np.ndarray, window: int = 5) -> np.ndarray:
    n = len(arr)
    half = window // 2
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = float(np.median(arr[max(0, i - half):min(n, i + half + 1)]))
    return out


def project_target_kinematics_metrology(
    tracked_bboxes: Dict[int, Sequence[float]],
    metrology_info: Dict[str, Any],
    match_ranges: Optional[Sequence[Tuple[int, int]]] = None,
    fps: float = 30.0,
) -> Tuple[Dict[int, Tuple[float, float]], Optional[Dict[str, Any]]]:
    """
    Directly project SAMURAI's continuous single-player `tracked_bboxes` {frame: (x, y, w, h)}
    through Single-View Perspective Metrology + camera-pan compensation.

    Avoids TWO grassroots failure modes:
    1. Sparse noisy 29-keypoint homographies (<50% coverage) disabling speed & distance completely.
    2. Nearest-YOLO-bbox matching (`_find_matched_player`) switching across overlapping players
       and injecting fake 38 km/h sprint jumps.
    """
    ctx = (metrology_info or {}).get("_context")
    if not ctx or not tracked_bboxes:
        return {}, None

    calib: MetrologyCalibration = ctx["calib"]
    per_frame_affine: Dict[int, np.ndarray] = ctx["per_frame_affine"]
    cum_du_px: np.ndarray = ctx["cum_du_px"]
    x_med: float = ctx["x_med"]
    z_med: float = ctx["z_med"]
    fit_scale: float = ctx["fit_scale"]
    fps_val = max(1.0, float(fps or ctx.get("fps") or 30.0))

    # 1. Extract valid SAMURAI foot pixels (fx, fy)
    raw_feet: List[Tuple[int, float, float]] = []
    for fi in sorted(tracked_bboxes.keys()):
        box = tracked_bboxes[fi]
        if not box or len(box) != 4:
            continue
        x, y, w, h = map(float, box)
        if w <= 2.0 or h <= 2.0 or not all(math.isfinite(v) for v in (x, y, w, h)):
            continue
        raw_feet.append((int(fi), x + w * 0.5, y + h))

    if len(raw_feet) < 5:
        return {}, None

    # Pre-smooth SAMURAI foot pixels within contiguous runs (gap <= 3) using a 7-frame
    # running median so 1-3px segmentation mask bottom-edge breathing does not get amplified
    # by foreshortened depth scale mpp_y.
    runs: List[List[Tuple[int, float, float]]] = [[raw_feet[0]]]
    for item in raw_feet[1:]:
        if item[0] - runs[-1][-1][0] <= 3:
            runs[-1].append(item)
        else:
            runs.append([item])

    smooth_feet: List[Tuple[int, float, float]] = []
    for run in runs:
        if len(run) >= 5:
            fxs = _median_filter_1d(np.array([r[1] for r in run], dtype=np.float64), 7)
            fys = _median_filter_1d(np.array([r[2] for r in run], dtype=np.float64), 7)
            for (fi, _, _), sx, sy in zip(run, fxs, fys):
                smooth_feet.append((fi, float(sx), float(sy)))
        else:
            smooth_feet.extend(run)

    # 2. Build pan-compensated minimap/heatmap `target_positions` {frame: (px_m, py_m)}
    kin_est = RobustKinematicSpeedEstimator(
        fps=fps_val,
        sg_window=11,
        sg_poly=2,
        deadband_kmh=1.8,
        max_speed_kmh=36.0,
        sprint_threshold_kmh=25.0,
        max_accel_mps2=7.0,
        vel_window_sec=0.28,
    )

    raw_pitch_pts: List[Tuple[int, float, float]] = []
    n_cum = len(cum_du_px)
    for fi, fx, fy in smooth_feet:
        if not 0 <= fi < n_cum:
            continue
        xz = _project_foot(ctx.get("projection", calib), ctx.get("view_maps"), cum_du_px, fi, fx, fy)
        if xz is None:
            continue
        px_m = float(np.clip(52.5 + (xz[0] - x_med) * fit_scale, 1.0, 104.0))
        py_m = float(np.clip(34.0 + (z_med - xz[1]) * fit_scale, 1.0, 67.0))
        raw_pitch_pts.append((fi, px_m, py_m))

    target_positions: Dict[int, Tuple[float, float]] = {}
    if raw_pitch_pts:
        f_arr = np.array([p[0] for p in raw_pitch_pts], dtype=np.int64)
        xy_arr = np.array([[p[1], p[2]] for p in raw_pitch_pts], dtype=np.float64)
        sm_xy = xy_arr.copy()
        if len(raw_pitch_pts) >= kin_est.sg_window:
            dt_s = np.maximum(1.0, np.diff(f_arr).astype(np.float64)) / fps_val
            step_v_kmh = (np.hypot(np.diff(xy_arr[:, 0]), np.diff(xy_arr[:, 1])) / dt_s) * 3.6
            breaks = np.flatnonzero((dt_s > 1.0) | (step_v_kmh > 45.0)) + 1
            for s_i, e_i in zip(np.concatenate(([0], breaks)), np.concatenate((breaks, [len(raw_pitch_pts)]))):
                if (e_i - s_i) >= kin_est.sg_window:
                    sm_xy[s_i:e_i] = kin_est._smooth_array(xy_arr[s_i:e_i])
        for (fi, _, _), (sx, sy) in zip(raw_pitch_pts, sm_xy):
            target_positions[int(fi)] = (
                round(float(np.clip(sx, 1.0, 104.0)), 2),
                round(float(np.clip(sy, 1.0, 67.0)), 2),
            )

    # 3. Integrate camera-pan-compensated physical metric displacement per match range
    from .target_player_continuous_kinematic_accumulator import TargetPlayerContinuousKinematicAccumulator

    if not match_ranges:
        max_f = smooth_feet[-1][0] + 1
        match_ranges = [(0, max_f)]

    acc = TargetPlayerContinuousKinematicAccumulator(fps=fps_val, reject_outliers=True)
    tracked_in_ranges = 0
    calibrated_in_ranges = 0
    peak_kin_speed = 0.0

    for rng_start, rng_end in match_ranges:
        sub_feet = [(fi, fx, fy) for fi, fx, fy in smooth_feet if rng_start <= fi < rng_end]
        tracked_in_ranges += sum(1 for fi in tracked_bboxes if rng_start <= fi < rng_end)
        if len(sub_feet) < 2:
            continue

        rel_pos: Dict[int, Tuple[float, float]] = {sub_feet[0][0]: (0.0, 0.0)}
        cx_m, cy_m = 0.0, 0.0
        for (f_prev, x_prev, y_prev), (f_curr, x_curr, y_curr) in zip(sub_feet, sub_feet[1:]):
            gap = f_curr - f_prev
            if gap <= 0 or gap > int(round(fps_val * 1.5)):
                rel_pos[f_curr] = (cx_m, cy_m)
                continue
            px_pred, py_pred = x_prev, y_prev
            for fk in range(f_prev + 1, f_curr + 1):
                M_k = per_frame_affine.get(fk)
                if M_k is not None:
                    nx = M_k[0, 0] * px_pred + M_k[0, 1] * py_pred + M_k[0, 2]
                    ny = M_k[1, 0] * px_pred + M_k[1, 1] * py_pred + M_k[1, 2]
                    px_pred, py_pred = nx, ny
            dx_m = (x_curr - px_pred) * calib.mpp_x(0.5 * (y_prev + y_curr))
            dy_m = (y_curr - py_pred) * calib.mpp_y(0.5 * (y_prev + y_curr))
            cx_m += dx_m
            cy_m += dy_m
            rel_pos[f_curr] = (cx_m, cy_m)

        # Smooth continuous trajectory segments with Savitzky-Golay before feeding accumulator
        f_sub = sorted(rel_pos.keys())
        xy_sub = np.array([rel_pos[f] for f in f_sub], dtype=np.float64)
        if len(f_sub) >= kin_est.sg_window:
            dt_sub = np.maximum(1.0, np.diff(np.array(f_sub, dtype=np.float64))) / fps_val
            v_sub = (np.hypot(np.diff(xy_sub[:, 0]), np.diff(xy_sub[:, 1])) / dt_sub) * 3.6
            brks = np.flatnonzero((dt_sub > 1.5) | (v_sub > 42.0)) + 1
            for s_i, e_i in zip(np.concatenate(([0], brks)), np.concatenate((brks, [len(f_sub)]))):
                if (e_i - s_i) >= kin_est.sg_window:
                    xy_sub[s_i:e_i] = kin_est._smooth_array(xy_sub[s_i:e_i])

        sm_rel = {f_sub[idx]: (float(xy_sub[idx, 0]), float(xy_sub[idx, 1])) for idx in range(len(f_sub))}
        kin_res = kin_est.compute_player_kinematics(sm_rel)
        for m_val in kin_res.values():
            if m_val.get("speed") is not None and m_val.get("speed_rejected") is None:
                peak_kin_speed = max(peak_kin_speed, float(m_val["speed"]))

        for idx, fi in enumerate(f_sub):
            calibrated_in_ranges += 1
            acc.add_point(
                frame_idx=fi,
                timestamp_s=fi / fps_val,
                x_m=float(xy_sub[idx, 0]),
                y_m=float(xy_sub[idx, 1]),
            )

    k_sum = acc.get_summary()
    valid_steps = sum(not p.is_gap and not p.is_clamped for p in acc.history[1:])
    if valid_steps < 5:
        return target_positions, None

    coverage = calibrated_in_ranges / float(max(1, tracked_in_ranges))
    max_spd = round(min(float(k_sum["max_speed_kmh"]), peak_kin_speed if peak_kin_speed > 0 else float(k_sum["max_speed_kmh"])), 1)
    summary = {
        "kinematics_source": "samurai_single_view_metrology",
        "speed_calibration_engine": "single_view_perspective_metrology",
        "calibration_tier": "REDUCED_ACCURACY",
        "tracked_frames": tracked_in_ranges,
        "calibrated_target_frames": calibrated_in_ranges,
        "pitch_coordinate_coverage_pct": round(coverage * 100.0, 1),
        "speed_samples": valid_steps,
        "speed_rejected_count": acc.velocity_clamped_count,
        "total_distance_m": round(float(k_sum["total_distance_m"]), 1),
        "avg_speed_kmh": round(float(k_sum["fifa_avg_speed_kmh"]), 1),
        "max_speed_kmh": max_spd,
        "sprint_count": int(k_sum["sprint_count"]),
        "speed_reliability": "approx",
        "speed_telemetry": {
            "fifa_avg_speed_kmh": k_sum["fifa_avg_speed_kmh"],
            "active_moving_avg_speed_kmh": k_sum["active_moving_avg_speed_kmh"],
            "speed_zones_m": k_sum["speed_zones_m"],
            "speed_zones_pct": k_sum["speed_zones_pct"],
            "sprint_count": k_sum["sprint_count"],
            "reliability_score": k_sum["reliability_score"],
        },
        "max_speed_unavailable_reason": None,
        "distance_unavailable_reason": None,
        "sprints_unavailable_reason": None,
    }
    return target_positions, summary


def stabilized_map_export(
    tracks, tracked_bboxes, target_positions, fps, width, height, steps
):
    """Use one reference for a fallback map, without modifying analytics inputs."""
    if not steps or len(steps) < (len(tracks["players"]) - 1) // 3:
        return tracks, target_positions
    if any(
        row.get("scene_cut") or row.get("continuity_break")
        for kind in ("players", "ball")
        for group in tracks.get(kind, ())
        for row in group.values()
    ):
        return tracks, target_positions
    # Keep the projection private to the export. Do not copy model intermediates,
    # full frames, detector pools or unrelated player features.
    view = {}
    for kind in ("players", "ball"):
        view[kind] = [
            {
                pid: {
                    key: row[key]
                    for key in (
                        "bbox",
                        "team",
                        "has_ball",
                        "panorama_outside",
                        "observation_source",
                        "interpolated",
                        "source_frame",
                        "is_estimated",
                        "confidence",
                    )
                    if key in row
                }
                for pid, row in group.items()
            }
            for group in tracks.get(kind, ())
        ]
    info = apply_single_view_metrology_fallback(
        view, fps, width, height, camera_steps=steps, stabilize_view=True
    )
    if not info.get("view_stabilized"):
        return tracks, target_positions
    for kind in ("players", "ball"):
        if any(
            "position_minimap" in original
            and "position_minimap" not in view[kind][i][pid]
            for i, group in enumerate(tracks.get(kind, ()))
            for pid, original in group.items()
        ):
            return tracks, target_positions
    if target_positions:
        target, _ = project_target_kinematics_metrology(tracked_bboxes, info, fps=fps)
        if not target_positions.keys() <= target.keys():
            return tracks, target_positions
        target_positions = target
    view["map_projection"] = "stabilized_single_view"
    return view, target_positions
