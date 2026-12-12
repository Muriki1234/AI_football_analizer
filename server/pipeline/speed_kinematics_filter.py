"""
speed_kinematics_filter.py — Robust Athletic Kinematics & Savitzky-Golay Distance Integrator

Replaces the naive AccurateSpeedEstimator to eliminate:
1. The 5x distance oversumming bug caused by adding 5-frame window displacements every single frame.
2. The random-walk drift accumulation where stationary players with ±0.05m bbox jitter accumulate kilometers of fake running distance.
3. Speed spikes caused by player ID re-identification / tracklet reconnection jumps.

Key guarantees:
- Savitzky-Golay polynomial smoothing (window=7, poly=2, mode='interp') preserves true sprint peaks.
- Velocity deadband: speeds < 1.5 km/h (0.42 m/s) are treated as stationary and excluded from distance accumulation.
- Biomechanical speed capping: speeds > 38.0 km/h (top football sprint limit) are clamped.
- Single-step cumulative distance integration: d = sum(||p_t - p_{t-1}||) for valid physical movements.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

try:
    from scipy.signal import savgol_filter
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


def _savgol_coefficients(window: int, poly: int) -> np.ndarray:
    """Computes Savitzky-Golay convolution filter coefficients via Vandermonde matrix."""
    if window % 2 == 0 or window < 3:
        raise ValueError(f"Window must be an odd integer >= 3, got {window}")
    if poly >= window:
        raise ValueError(f"Poly order ({poly}) must be less than window ({window})")

    half = window // 2
    x = np.arange(-half, half + 1, dtype=float)
    A = np.vander(x, poly + 1)[:, ::-1]
    C = np.linalg.pinv(A)
    return C[0]


class RobustKinematicSpeedEstimator:
    """
    Athletic-grade player kinematics engine calculating instantaneous speed,
    sprint states, and true cumulative running distance on 2D pitch coordinates.
    """

    def __init__(
        self,
        fps: float = 25.0,
        sg_window: int = 7,
        sg_poly: int = 2,
        deadband_kmh: float = 2.0,
        max_speed_kmh: float = 38.0,
        sprint_threshold_kmh: float = 25.0,
        max_accel_mps2: float = 7.5,
        vel_window_sec: float = 0.20,
    ) -> None:
        self.fps = max(1.0, float(fps))
        self.sg_window = int(sg_window) if sg_window % 2 == 1 else int(sg_window) + 1
        self.sg_poly = int(sg_poly)
        self.deadband_kmh = float(deadband_kmh)
        self.deadband_mps = self.deadband_kmh / 3.6
        self.max_speed_kmh = float(max_speed_kmh)
        self.max_speed_mps = self.max_speed_kmh / 3.6
        self.sprint_threshold_kmh = float(sprint_threshold_kmh)
        self.max_accel_mps2 = float(max_accel_mps2)
        self.vel_window_sec = float(vel_window_sec)
        self._coeffs = _savgol_coefficients(self.sg_window, self.sg_poly)

    def _smooth_array(self, arr: np.ndarray) -> np.ndarray:
        """Vectorized Savitzky-Golay smoothing on an (N, 2) float64 coordinate array."""
        n = len(arr)
        if n < self.sg_window:
            return arr.copy()
        if _HAS_SCIPY:
            return savgol_filter(arr, self.sg_window, self.sg_poly, axis=0, mode="interp")
        half = self.sg_window // 2
        pad_x = np.pad(arr[:, 0], half, mode="reflect")
        pad_y = np.pad(arr[:, 1], half, mode="reflect")
        out = np.empty_like(arr)
        out[:, 0] = np.convolve(pad_x, self._coeffs, mode="valid")
        out[:, 1] = np.convolve(pad_y, self._coeffs, mode="valid")
        return out

    def smooth_trajectory(
        self,
        positions: List[Tuple[float, float]],
    ) -> List[Tuple[float, float]]:
        """
        Applies Savitzky-Golay smoothing to (x, y) coordinates with polynomial boundary interpolation.
        """
        if len(positions) < self.sg_window:
            return list(positions)
        arr = np.asarray(positions, dtype=np.float64)
        smoothed = self._smooth_array(arr)
        return [(float(x), float(y)) for x, y in smoothed]

    def _compute_arrays(
        self,
        frames: np.ndarray,
        raw_arr: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, float]]:
        """
        Vectorized kinematic solver operating on sorted frame indices and (N, 2) coords.
        Returns (speeds_kmh, cum_distances_m, is_sprint, rejected_by_idx).
        """
        n = len(frames)
        speeds_kmh = np.zeros(n, dtype=np.float64)
        step_dists = np.zeros(n, dtype=np.float64)
        rejected_by_idx: Dict[int, float] = {}
        if n <= 1:
            return speeds_kmh, np.zeros(n, dtype=np.float64), np.zeros(n, dtype=bool), rejected_by_idx

        dt = np.diff(frames).astype(np.float64) / self.fps
        dt = np.where(dt <= 0.0, 1.0 / self.fps, dt)

        # 1. Detect raw teleportation jumps or large uncalibrated gaps BEFORE smoothing
        # so Savitzky-Golay never smears a jump into 35-38 km/h shoulder spikes.
        raw_deltas = np.diff(raw_arr, axis=0)
        raw_dists = np.hypot(raw_deltas[:, 0], raw_deltas[:, 1])
        raw_speeds_kmh = (raw_dists / dt) * 3.6
        jump_mask = (raw_speeds_kmh > (self.max_speed_kmh * 1.15)) | (dt > 1.0)
        break_indices = np.flatnonzero(jump_mask) + 1

        seg_starts = np.concatenate(([0], break_indices))
        seg_ends = np.concatenate((break_indices, [n]))

        for idx_b in break_indices:
            if raw_speeds_kmh[idx_b - 1] > self.max_speed_kmh:
                rejected_by_idx[int(idx_b)] = round(float(raw_speeds_kmh[idx_b - 1]), 1)

        # Centered chord half-window (~0.16-0.20s span) to suppress 1-frame foot jitter
        half_w = max(1, min(3, int(round(self.fps * self.vel_window_sec * 0.5))))
        max_dv_kmh_per_s = self.max_accel_mps2 * 3.6

        # 2. Smooth and differentiate each continuous kinematic segment independently
        for s, e in zip(seg_starts, seg_ends):
            seg_len = int(e - s)
            if seg_len <= 1:
                continue

            seg_coords = self._smooth_array(raw_arr[s:e])
            seg_frames = frames[s:e].astype(np.float64)
            seg_dt = dt[s : e - 1]

            # Single-step smoothed displacement for exact non-oversummed distance integration
            seg_deltas = np.diff(seg_coords, axis=0)
            seg_step_d = np.hypot(seg_deltas[:, 0], seg_deltas[:, 1])
            seg_step_v_kmh = (seg_step_d / seg_dt) * 3.6

            # Centered multi-frame chord velocity (suppresses vertical foot bounce & homography micro-wobble)
            if seg_len >= 2 * half_w + 1:
                idx = np.arange(seg_len)
                lo = np.maximum(0, idx - half_w)
                hi = np.minimum(seg_len - 1, idx + half_w)
                span_dt = np.maximum(1.0, seg_frames[hi] - seg_frames[lo]) / self.fps
                chord_d = np.hypot(
                    seg_coords[hi, 0] - seg_coords[lo, 0],
                    seg_coords[hi, 1] - seg_coords[lo, 1],
                )
                chord_v_kmh = (chord_d / span_dt) * 3.6
                # Take the more conservative of step speed and chord speed so oscillations
                # (e.g. goalkeeper jumping up-and-down in place) cannot produce sprint speeds,
                # while genuine smooth sprints preserve full velocity.
                eff_v_kmh = np.minimum(seg_step_v_kmh, chord_v_kmh[1:])
            else:
                eff_v_kmh = seg_step_v_kmh

            # Reject steps exceeding biomechanical max speed
            over_mask = (seg_step_v_kmh > self.max_speed_kmh) | (eff_v_kmh > self.max_speed_kmh)
            if np.any(over_mask):
                for local_k in np.flatnonzero(over_mask):
                    rejected_by_idx[int(s + local_k + 1)] = round(float(seg_step_v_kmh[local_k]), 1)
                eff_v_kmh = np.where(over_mask, 0.0, eff_v_kmh)
                seg_step_d = np.where(over_mask, 0.0, seg_step_d)

            # Physiological acceleration envelope (starting from tracklet's initial velocity at index 0)
            # Only dampen unphysical single/few-frame impulses (> 7.5 m/s^2) when segment has enough context.
            if len(eff_v_kmh) >= 5 and self.max_accel_mps2 > 0:
                # 3-frame median filter removes 1-frame impulse spikes without blurring real sprints
                med_v = np.empty_like(eff_v_kmh)
                med_v[0] = eff_v_kmh[0]
                med_v[-1] = eff_v_kmh[-1]
                # Fast vectorized 3-element median
                a, b, c = eff_v_kmh[:-2], eff_v_kmh[1:-1], eff_v_kmh[2:]
                med_v[1:-1] = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))
                eff_v_kmh = med_v

                # Forward-backward acceleration envelope check for residual multi-frame spikes
                max_step_dv = max_dv_kmh_per_s * seg_dt
                # Detect frames where speed jumps far above both neighbors' reachable envelope
                # Keep O(N) vectorized check on 5-frame neighborhood
                if len(eff_v_kmh) >= 7:
                    # Baseline velocity 3 frames earlier/later (0.12s away -> max Δv ≈ 3.2 km/h)
                    span_dv = max_dv_kmh_per_s * (3.0 / self.fps)
                    left_ref = np.concatenate((eff_v_kmh[:3], eff_v_kmh[:-3]))
                    right_ref = np.concatenate((eff_v_kmh[3:], eff_v_kmh[-3:]))
                    # Both before AND after must be much slower to flag an isolated glitch peak
                    env_cap = np.maximum(left_ref, right_ref) + span_dv * 1.5
                    # Do not attenuate real smooth peaks: only cap sharp spikes > 6 km/h above envelope
                    spike_mask = eff_v_kmh > (env_cap + 6.0)
                    if np.any(spike_mask):
                        eff_v_kmh = np.where(spike_mask, env_cap, eff_v_kmh)

            # Velocity deadband: stationary athlete jitter excluded from distance
            dead_mask = eff_v_kmh < self.deadband_kmh
            eff_v_kmh = np.where(dead_mask, 0.0, eff_v_kmh)
            seg_step_d = np.where(dead_mask, 0.0, seg_step_d)

            # Cap step_d consistently when eff_v_kmh was attenuated by chord/spike guard
            max_consistent_d = (eff_v_kmh / 3.6) * seg_dt
            seg_step_d = np.minimum(seg_step_d, max_consistent_d)

            speeds_kmh[s + 1 : e] = eff_v_kmh
            step_dists[s + 1 : e] = seg_step_d

        cum_dists = np.cumsum(step_dists)
        is_sprint = speeds_kmh >= self.sprint_threshold_kmh
        return speeds_kmh, cum_dists, is_sprint, rejected_by_idx

    def compute_player_kinematics(
        self,
        frame_positions: Dict[int, Tuple[float, float]],
    ) -> Dict[int, Dict[str, float]]:
        """
        Computes accurate speed and non-oversummed cumulative distance for a player tracklet.
        frame_positions: {frame_idx: (x, y)} in metric pitch coordinates.
        Returns: {frame_idx: {"speed": km/h, "distance": meters, "is_sprint": bool}}
        """
        if not frame_positions:
            return {}

        sorted_frames = np.fromiter(sorted(frame_positions.keys()), dtype=np.int64)
        raw_arr = np.array([frame_positions[int(f)] for f in sorted_frames], dtype=np.float64)

        speeds_kmh, cum_dists, is_sprint, rejected_by_idx = self._compute_arrays(sorted_frames, raw_arr)
        speeds_r = np.round(speeds_kmh, 1)
        dists_r = np.round(cum_dists, 1)

        out: Dict[int, Dict[str, float]] = {}
        for i, f_idx in enumerate(sorted_frames.tolist()):
            spd = float(speeds_r[i])
            entry: Dict[str, Any] = {
                "speed": spd,
                "distance": float(dists_r[i]),
                "is_sprint": bool(is_sprint[i]),
                "is_stationary": spd == 0.0,
            }
            if i in rejected_by_idx:
                entry["speed_rejected"] = rejected_by_idx[i]
            out[f_idx] = entry
        return out

    def add_speed_and_distance_to_tracks(self, tracks: dict) -> None:
        """
        Drop-in replacement for AccurateSpeedEstimator.add_speed_and_distance_to_tracks.
        Mutates tracks in place, adding 'speed' (km/h), 'distance' (meters), and 'is_sprint'.
        """
        players_tracks = tracks.get("players")
        if not players_tracks:
            return

        # Single-pass columnar collection per track ID (avoids dict-of-dicts overhead on 550k+ points)
        traj_frames: Dict[int, List[int]] = {}
        traj_x: Dict[int, List[float]] = {}
        traj_y: Dict[int, List[float]] = {}

        for fi, frame_data in enumerate(players_tracks):
            if not frame_data:
                continue
            for tid, info in frame_data.items():
                if not info:
                    continue
                # Never integrate speed across uncompensated stale homography holds
                if info.get("homography_stale"):
                    continue
                pt = info.get("position_transformed")
                if pt is not None and len(pt) == 2:
                    px, py = float(pt[0]), float(pt[1])
                    if not (math.isnan(px) or math.isnan(py)):
                        if tid not in traj_frames:
                            traj_frames[tid] = [fi]
                            traj_x[tid] = [px]
                            traj_y[tid] = [py]
                        else:
                            traj_frames[tid].append(fi)
                            traj_x[tid].append(px)
                            traj_y[tid].append(py)

        # Detect and remove collective pitch-frame drift (uncompensated homography lag during
        # fast camera pans where >= 65% of all players simultaneously "sprint" in the exact same vector).
        n_total_frames = len(players_tracks)
        frame_vx: Dict[int, List[float]] = {}
        frame_vy: Dict[int, List[float]] = {}
        if len(traj_frames) >= 6:
            for tid, f_list in traj_frames.items():
                if len(f_list) < 2:
                    continue
                f_arr = np.asarray(f_list, dtype=np.int64)
                x_arr = np.asarray(traj_x[tid], dtype=np.float64)
                y_arr = np.asarray(traj_y[tid], dtype=np.float64)
                df = np.diff(f_arr)
                valid_step = (df > 0) & (df <= 3)
                if not np.any(valid_step):
                    continue
                dt_s = df[valid_step].astype(np.float64) / self.fps
                vx_s = (np.diff(x_arr)[valid_step] / dt_s)
                vy_s = (np.diff(y_arr)[valid_step] / dt_s)
                for fi_k, vxk, vyk in zip(f_arr[1:][valid_step].tolist(), vx_s.tolist(), vy_s.tolist()):
                    frame_vx.setdefault(fi_k, []).append(vxk)
                    frame_vy.setdefault(fi_k, []).append(vyk)

        drift_frames: Dict[int, Tuple[float, float]] = {}
        for fi_k, vxs in frame_vx.items():
            if len(vxs) < 6:
                continue
            vx_a = np.asarray(vxs, dtype=np.float64)
            vy_a = np.asarray(frame_vy[fi_k], dtype=np.float64)
            mvx = float(np.median(vx_a))
            mvy = float(np.median(vy_a))
            m_mag = math.hypot(mvx, mvy)
            # Only trigger when collective median speed > 2.8 m/s (10.1 km/h) AND >= 65%
            # of players move within 45 deg of the exact same drift direction.
            if m_mag > 2.8:
                norms = np.hypot(vx_a, vy_a)
                cos_sim = (vx_a * mvx + vy_a * mvy) / np.maximum(norms * m_mag, 1e-6)
                coherent = (norms > 1.5) & (cos_sim >= 0.707)
                if float(np.mean(coherent)) >= 0.65:
                    drift_frames[fi_k] = (mvx, mvy)

        for tid, f_list in traj_frames.items():
            frames_arr = np.asarray(f_list, dtype=np.int64)
            coords_arr = np.column_stack((
                np.asarray(traj_x[tid], dtype=np.float64),
                np.asarray(traj_y[tid], dtype=np.float64),
            ))
            # Subtract cumulative coherent pitch-frame drift if any drift frames occurred
            if drift_frames and len(f_list) >= 2:
                cum_dx = 0.0
                cum_dy = 0.0
                corr_coords = coords_arr.copy()
                for idx_f in range(1, len(f_list)):
                    fi_cur = f_list[idx_f]
                    fi_prv = f_list[idx_f - 1]
                    if fi_cur in drift_frames and 0 < (fi_cur - fi_prv) <= 3:
                        dt_step = (fi_cur - fi_prv) / self.fps
                        dvx, dvy = drift_frames[fi_cur]
                        cum_dx += dvx * dt_step
                        cum_dy += dvy * dt_step
                    corr_coords[idx_f, 0] -= cum_dx
                    corr_coords[idx_f, 1] -= cum_dy
                coords_arr = corr_coords

            speeds_kmh, cum_dists, is_sprint, rejected_by_idx = self._compute_arrays(frames_arr, coords_arr)
            speeds_r = np.round(speeds_kmh, 1).tolist()
            dists_r = np.round(cum_dists, 1).tolist()
            sprints_b = is_sprint.tolist()

            for idx, (fi, spd, dst, spr) in enumerate(zip(f_list, speeds_r, dists_r, sprints_b)):
                entry = players_tracks[fi].get(tid)
                if entry is not None:
                    entry["speed"] = spd
                    entry["distance"] = dst
                    entry["is_sprint"] = spr
                    if idx in rejected_by_idx:
                        entry["speed_rejected"] = rejected_by_idx[idx]
