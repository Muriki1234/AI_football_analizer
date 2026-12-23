"""
ball_trajectory_physics_interpolator.py - Global Multi-Hypothesis Ball Resolver,
Ballistic Dropout Bridger & 2D Pitch Trajectory Stabilizer.

Solves three major grassroots football ball-tracking instabilities:
1. Static sideline/background clutter (spare balls, cones, white shoes, field marks)
   hijacking greedy frame-by-frame tracking during short ball occlusions.
2. Single-frame false-positive teleports and cross-teleport interpolation/blurring.
3. Minimap ground-plane depth explosions when an airborne ball rises toward the
   horizon line (y -> y_horizon).
"""

from __future__ import annotations
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

logger = logging.getLogger(__name__)


def _running_median(values: np.ndarray, window: int) -> np.ndarray:
    """Centered running median with edge shrinking (no padding artefacts)."""
    n = len(values)
    half = window // 2
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out[i] = float(np.median(values[lo:hi]))
    return out


def _moving_foot_support(nodes, players_tracks):
    """Rank existing candidates only. Never upgrade detector confidence or assert control."""
    supported = set()
    if not players_tracks:
        return supported
    recent = {}
    for idx, (frame, x, y, _, bh, confidence, rec) in enumerate(nodes):
        if (
            frame >= len(players_tracks)
            or confidence < 0.18
            or rec.get("ball_role")
            in ("spare", "not_ball", "not_match_ball", "uncertain", "unknown")
            or rec.get("on_pitch") is False
            or rec.get("active_play") is False
        ):
            continue
        for pid, row in players_tracks[frame].items():
            box = row.get("bbox")
            if (
                box is None
                or len(box) != 4
                or row.get("interpolated")
                or row.get("is_estimated")
                or row.get("on_pitch") is False
                or row.get("observation_source") != "detector"
            ):
                continue
            left, top, right, bottom = box
            h = bottom - top
            if (
                h <= 0
                or not 0.04 * h <= bh <= 0.28 * h
                or y - bh / 2 > bottom + 0.05 * h
            ):
                continue
            if math.hypot(x - (left + right) / 2, y - bottom) > 0.60 * h:
                continue
            history = [j for j in recent.get(pid, []) if frame - nodes[j][0] <= 12]
            for j in history:
                prev, px, py, _, _, conf, _ = nodes[j]
                if (
                    prev != frame
                    and max(conf, confidence) >= 0.36
                    and 0.10 * h <= math.hypot(x - px, y - py) <= h
                ):
                    supported.update((idx, j))
            recent[pid] = history + [idx]
    return supported


def resolve_global_ball_trajectory(
    raw_candidates_by_frame: Dict[int, List[Dict[str, Any]]],
    total_frames: int,
    players_tracks: Optional[Sequence[Dict[int, Dict[str, Any]]]] = None,
    *, use_foot_support: bool = False,
) -> List[Dict[int, Dict[str, Any]]]:
    """
    Globally resolve the match-ball detection sequence across all sampled frames
    using static-clutter suppression + DAG dynamic programming (Viterbi path) +
    bidirectional excursion pruning.
    """
    out_tracks: List[Dict[int, Dict[str, Any]]] = [{} for _ in range(total_frames)]
    if not raw_candidates_by_frame or total_frames <= 0:
        return out_tracks

    # 1. Estimate playfield vertical envelope from tracked players (if available)
    min_player_head_y: Optional[float] = None
    if players_tracks:
        head_ys: List[float] = []
        for row in players_tracks[::3]:
            if not row:
                continue
            for pinfo in row.values():
                bb = pinfo.get("bbox") if pinfo else None
                if bb and len(bb) == 4 and bb[3] > bb[1]:
                    head_ys.append(float(bb[1]))
        if len(head_ys) >= 20:
            min_player_head_y = float(np.percentile(head_ys, 2))

    # 2. Flatten valid raw candidates: (fidx, cx, cy, w, h, conf, rec)
    nodes: List[Tuple[int, float, float, float, float, float, Dict[str, Any]]] = []
    frame_max_conf: Dict[int, Tuple[float, float, float]] = {}  # fidx -> (conf, cx, cy)

    for fidx in sorted(raw_candidates_by_frame.keys()):
        if not (0 <= int(fidx) < total_frames):
            continue
        cands = raw_candidates_by_frame[fidx] or []
        best_c = -1.0
        best_xy = (0.0, 0.0)
        for rec in cands:
            bb = rec.get("bbox")
            if not bb or len(bb) != 4:
                continue
            w = float(bb[2] - bb[0])
            h = float(bb[3] - bb[1])
            if w <= 1.0 or h <= 1.0:
                continue
            aspect = w / h
            if not (0.40 <= aspect <= 2.50) or max(w, h) > 120.0:
                continue
            conf = float(rec.get("confidence", 0.0))
            if conf < 0.10:
                continue
            cx = (float(bb[0]) + float(bb[2])) * 0.5
            cy = (float(bb[1]) + float(bb[3])) * 0.5
            # Reject weak clutter high in trees/stands far above all player heads
            if min_player_head_y is not None and cy < (min_player_head_y - 80.0) and conf < 0.52:
                continue
            nodes.append((int(fidx), cx, cy, w, h, conf, rec))
            if conf > best_c:
                best_c = conf
                best_xy = (cx, cy)
        if best_c >= 0.0:
            frame_max_conf[int(fidx)] = (best_c, best_xy[0], best_xy[1])

    if not nodes:
        return out_tracks

    # 3. Suppress chronic low-confidence static background clutter hotspots
    # (e.g. spare balls on touchlines, cones, bags, white line marks that repeatedly
    # fire at ~0.12..0.38 while a strong active match ball >=0.42 is elsewhere).
    coords = np.array([[n[1], n[2]] for n in nodes], dtype=np.float64)
    fidxs_arr = np.array([n[0] for n in nodes], dtype=np.int64)
    confs_arr = np.array([n[5] for n in nodes], dtype=np.float64)

    # In a camera pan the active ball can remain near screen center.
    protected = _moving_foot_support(nodes, players_tracks) if use_foot_support else set()
    keep_mask = np.ones(len(nodes), dtype=bool)
    for i in range(len(nodes)):
        if i in protected or confs_arr[i] >= 0.48:
            continue
        dx = coords[:, 0] - coords[i, 0]
        dy = coords[:, 1] - coords[i, 1]
        near = np.flatnonzero((dx * dx + dy * dy) <= (28.0 * 28.0))
        if len(near) < 3:
            continue
        f_span = int(fidxs_arr[near].max() - fidxs_arr[near].min())
        if f_span < 42:
            continue
        if float(np.percentile(confs_arr[near], 90)) >= 0.48:
            continue
        # Count how many frames in this spatial hotspot co-occur with a stronger
        # active ball candidate far away (>140px)
        dominated_frames = 0
        for j in near:
            fj = int(fidxs_arr[j])
            best_f = frame_max_conf.get(fj)
            if best_f is not None:
                b_conf, bx, by = best_f
                if b_conf >= max(0.40, float(confs_arr[j]) + 0.14):
                    if math.hypot(bx - coords[j, 0], by - coords[j, 1]) > 140.0:
                        dominated_frames += 1
        if dominated_frames >= 2:
            keep_mask[i] = False

    # 3b. Suppress chronic stationary spare balls (e.g. a spare ball sitting motionless
    # beside the goal/touchline for >=2s with near-zero spread <=12px), EVEN IF its
    # detector confidence is high (>0.50), ONLY when another ball candidate co-occurs
    # simultaneously in the same time window (>45px away on >=3 frames). This preserves
    # genuine dead-ball restarts (free kicks / corners) where the single match ball sits
    # still before being kicked.
    active_idx = np.flatnonzero(keep_mask)
    if len(active_idx) >= 8:
        checked_static = set()
        for idx_i in active_idx:
            if not keep_mask[idx_i] or idx_i in protected or idx_i in checked_static:
                continue
            dx = coords[active_idx, 0] - coords[idx_i, 0]
            dy = coords[active_idx, 1] - coords[idx_i, 1]
            local_mask = (dx * dx + dy * dy) <= (12.0 * 12.0)
            cluster = active_idx[local_mask]
            if len(cluster) < 8:
                continue
            c_min_f = int(fidxs_arr[cluster].min())
            c_max_f = int(fidxs_arr[cluster].max())
            if c_max_f - c_min_f < 54:
                continue
            ptp_x = float(np.ptp(coords[cluster, 0]))
            ptp_y = float(np.ptp(coords[cluster, 1]))
            if max(ptp_x, ptp_y) > 12.0:
                continue
            # Require simultaneous co-occurrence of another CONFIDENT (>=0.35) AND MOVING (>=25px)
            # ball (>45px away) during the same [c_min_f, c_max_f] window so weak background noise
            # never suppresses a genuine dead-ball restart.
            far_in_window = active_idx[
                ((dx * dx + dy * dy) > (45.0 * 45.0))
                & (fidxs_arr[active_idx] >= c_min_f)
                & (fidxs_arr[active_idx] <= c_max_f)
                & (confs_arr[active_idx] >= 0.35)
            ]
            if len(np.unique(fidxs_arr[far_in_window])) >= 3:
                far_ptp = max(
                    float(np.ptp(coords[far_in_window, 0])),
                    float(np.ptp(coords[far_in_window, 1])),
                )
                if far_ptp >= 25.0 and not any(int(c) in protected for c in cluster):
                    keep_mask[cluster] = False
            checked_static.update(int(c) for c in cluster)

    surviving = [nodes[i] for i in range(len(nodes)) if keep_mask[i]]
    if not surviving:
        return out_tracks

    def _max_spd_at_y(y_px: float) -> float:
        # Perspective-aware max ball pixel speed: ~34 px/frame near far touchline (y<=380),
        # scaling smoothly up to ~74 px/frame in the close foreground (y>=880) on 1080p @ 30fps.
        t = max(0.0, min(1.0, (y_px - 380.0) / 500.0))
        return 34.0 + 40.0 * t

    # Precompute whether each node has at least one plausible short-range kinematic partner
    m = len(surviving)
    has_kin_partner = [False] * m
    for i in range(m):
        fi, xi, yi, _, _, ci, _ = surviving[i]
        for j in range(i + 1, m):
            fj, xj, yj, _, _, cj, _ = surviving[j]
            dt = fj - fi
            if dt > 9:
                break
            if dt <= 0:
                continue
            spd = math.hypot(xj - xi, yj - yi) / dt
            if spd <= _max_spd_at_y(0.5 * (yi + yj)) and max(ci, cj) >= 0.36 and min(ci, cj) >= 0.18:
                has_kin_partner[i] = True
                has_kin_partner[j] = True

    # 4. Global DAG Dynamic Programming over surviving detection nodes
    supported = {j for j, i in enumerate(np.flatnonzero(keep_mask)) if i in protected} if protected else set()
    dp_score = [-1e9] * m
    dp_prev = [-1] * m

    for i in range(m):
        fi, xi, yi, _, _, ci, _ = surviving[i]
        node_val = ci - 0.22 + (0.32 if i in supported else 0.0)
        # Starting a track cold requires confident detection or strong kinematic pair support
        if ci >= 0.44 or has_kin_partner[i]:
            dp_score[i] = max(0.01, node_val)

        # Scan backward within lookback horizon
        best_prev_with_jump: float = -1e9
        best_prev_jump_idx: int = -1

        for p in range(i - 1, -1, -1):
            fp, xp, yp, _, _, cp, _ = surviving[p]
            dt = fi - fp
            if dt <= 0:
                continue
            if dt > 120:
                if dp_score[p] > best_prev_with_jump:
                    best_prev_with_jump = dp_score[p]
                    best_prev_jump_idx = p
                if dt > 240:
                    break
                continue

            if dp_score[p] < -1e8:
                continue

            dist = math.hypot(xi - xp, yi - yp)
            spd = dist / dt
            y_lim = _max_spd_at_y(0.5 * (yi + yp))

            # Never allow a >130px jump onto a low-confidence (<0.34) candidate,
            # or a >12-frame gap continuation onto a very weak (<0.25) static candidate
            if (dist > 130.0 and ci < 0.34) or (dt > 12 and ci < 0.25):
                continue

            # Case A0: Same-spot player-shielding occlusion hold (ball hidden at player's feet <=1.5s)
            if 9 < dt <= 45 and dist <= 90.0 and ci >= 0.38:
                cand_score = dp_score[p] + node_val + 0.16 - 0.004 * dt
                if cand_score > dp_score[i]:
                    dp_score[i] = cand_score
                    dp_prev[i] = p
                continue

            # Case A: Same-segment physical ball transition
            max_spd = y_lim if dt <= 6 else (y_lim * 0.82 if dt <= 15 else y_lim * 0.62)
            max_dist = max(460.0, y_lim * 8.0)
            if dt <= 24 and spd <= max_spd and dist <= max_dist:
                trans = 0.34 * math.exp(-spd / 24.0) - 0.012 * (dt - 1)
                pp = dp_prev[p]
                if pp >= 0:
                    fpp, xpp, ypp = surviving[pp][0], surviving[pp][1], surviving[pp][2]
                    dt_prev = fp - fpp
                    if 1 <= dt_prev <= 15 and math.hypot(xp - xpp, yp - ypp) / dt_prev <= _max_spd_at_y(0.5 * (yp + ypp)):
                        vx = (xp - xpp) / dt_prev
                        vy = (yp - ypp) / dt_prev
                        pred_x = xp + vx * dt
                        pred_y = yp + vy * dt
                        err_per_f = math.hypot(xi - pred_x, yi - pred_y) / dt
                        if err_per_f < 12.0:
                            trans += 0.24
                        elif err_per_f > 26.0:
                            ux, uy = xp - xpp, yp - ypp
                            wx, wy = xi - xp, yi - yp
                            nu = math.hypot(ux, uy)
                            nw = math.hypot(wx, wy)
                            if nu > 15.0 and nw > 15.0:
                                cos_ang = (ux * wx + uy * wy) / (nu * nw)
                                if cos_ang < -0.30 and ci < 0.62:
                                    trans -= 0.55

                cand_score = dp_score[p] + node_val + trans
                if cand_score > dp_score[i]:
                    dp_score[i] = cand_score
                    dp_prev[i] = p

            # Case B: Legitimate new-segment start after occlusion / long kick
            elif dt >= 9 and (ci >= 0.45 or has_kin_partner[i]):
                cand_score = dp_score[p] + node_val - 0.36 - 0.001 * min(dt, 90)
                if cand_score > dp_score[i]:
                    dp_score[i] = cand_score
                    dp_prev[i] = p

        if best_prev_jump_idx >= 0 and (ci >= 0.45 or has_kin_partner[i]):
            cand_score = best_prev_with_jump + node_val - 0.45
            if cand_score > dp_score[i]:
                dp_score[i] = cand_score
                dp_prev[i] = best_prev_jump_idx

    # Backtrack optimal global sequence
    best_end = int(np.argmax(dp_score))
    if dp_score[best_end] <= 0.0:
        return out_tracks

    path_indices: List[int] = []
    cur = best_end
    while cur >= 0:
        path_indices.append(cur)
        cur = dp_prev[cur]
    path_indices.reverse()
    chosen = [surviving[idx] for idx in path_indices]

    # 5. Bidirectional A -> B -> C excursion pruning (remove isolated 1-2 node teleports
    # between two mutually consistent segments)
    cleaned = list(chosen)
    changed = True
    while changed and len(cleaned) >= 3:
        changed = False
        i = 1
        while i < len(cleaned) - 1:
            f_a, xa, ya = cleaned[i - 1][0], cleaned[i - 1][1], cleaned[i - 1][2]
            f_b, xb, yb, _, _, cb, _ = cleaned[i]
            f_c, xc, yc = cleaned[i + 1][0], cleaned[i + 1][1], cleaned[i + 1][2]
            dt_ac = f_c - f_a
            d_ab = math.hypot(xb - xa, yb - ya)
            d_bc = math.hypot(xc - xb, yc - yb)
            d_ac = math.hypot(xc - xa, yc - ya)
            # If A -> C is a plausible direct ball flight, while B jumps wildly off-chord
            if 2 <= dt_ac <= 30 and (d_ac / dt_ac) <= 34.0:
                alpha = (f_b - f_a) / float(dt_ac)
                chord_x = xa + alpha * (xc - xa)
                chord_y = ya + alpha * (yc - ya)
                dev = math.hypot(xb - chord_x, yb - chord_y)
                if dev > 110.0 and (d_ab / max(1, f_b - f_a) > 36.0 or d_bc / max(1, f_c - f_b) > 36.0) and cb < 0.65:
                    cleaned.pop(i)
                    changed = True
                    continue
            i += 1

    # 6. Group into continuous kinematic segments and drop unconfirmed / static-clutter segments
    segments: List[List[Tuple[int, float, float, float, float, float, Dict[str, Any]]]] = []
    for node in cleaned:
        if not segments:
            segments.append([node])
            continue
        prev = segments[-1][-1]
        dt = node[0] - prev[0]
        dist = math.hypot(node[1] - prev[1], node[2] - prev[2])
        y_lim = _max_spd_at_y(0.5 * (node[2] + prev[2]))
        max_spd = y_lim if dt <= 6 else (y_lim * 0.82 if dt <= 15 else y_lim * 0.62)
        same_spot_hold = (dt <= 45 and dist <= 90.0)
        if same_spot_hold or (dt <= 24 and (dist / max(1, dt)) <= max_spd and dist <= max(460.0, y_lim * 8.0)):
            segments[-1].append(node)
        else:
            segments.append([node])

    for seg in segments:
        max_c = max(n[5] for n in seg)
        if len(seg) == 1 and max_c < 0.56:
            continue
        if len(seg) == 2 and max_c < 0.38:
            continue
        # Reject entire low-confidence static sideline clutter segments (e.g. spare ball / cone
        # sitting motionless <25px with max_conf < 0.44 across many frames)
        xs_s = [n[1] for n in seg]
        ys_s = [n[2] for n in seg]
        spatial_span = math.hypot(max(xs_s) - min(xs_s), max(ys_s) - min(ys_s))
        if max_c < 0.44 and spatial_span < 28.0:
            continue
        if max_c < 0.36:
            continue
        for fidx, cx, cy, w, h, conf, rec in seg:
            rec_copy = dict(rec)
            rec_copy["bbox"] = [
                round(cx - w * 0.5, 2),
                round(cy - h * 0.5, 2),
                round(cx + w * 0.5, 2),
                round(cy + h * 0.5, 2),
            ]
            rec_copy["interpolated"] = False
            out_tracks[fidx][1] = rec_copy

    return out_tracks


class BallTrajectoryPhysicsInterpolator:
    """
    Interpolates and stabilizes ball trajectories using parabolic ballistic flight dynamics.
    """

    def __init__(
        self,
        max_dropout_gap: int = 9,
        max_physical_speed_px_per_frame: float = 72.0,
        max_bridge_distance_px: float = 340.0,
        min_track_observations: int = 3,
    ):
        self.max_dropout_gap = max_dropout_gap
        self.max_physical_speed_px_per_frame = max_physical_speed_px_per_frame
        self.max_bridge_distance_px = max_bridge_distance_px
        self.min_track_observations = min_track_observations

    def interpolate_ball_trajectory(
        self,
        raw_ball_tracks: List[Dict[int, Dict[str, Any]]],
        total_frames: int,
    ) -> List[Dict[int, Dict[str, Any]]]:
        """
        Takes per-frame ball tracks: [ {1: {"bbox": [x1, y1, x2, y2]}}, ... ]
        Filters isolated single-point teleport spikes, bridges short kinematic dropouts
        with ballistic parabolic interpolation (strictly NEVER bridging across segment breaks),
        and smooths per-segment detector jitter.
        """
        observations: Dict[int, Tuple[float, float, float, float, Dict[str, Any]]] = {}
        for fi, fdict in enumerate(raw_ball_tracks[:total_frames]):
            if not fdict:
                continue
            item = fdict.get(1) or (list(fdict.values())[0] if len(fdict) > 0 else None)
            if item and "bbox" in item:
                # If called a second time on already-interpolated tracks, only keep real observations
                if item.get("interpolated", False):
                    continue
                b = item["bbox"]
                if len(b) == 4 and b[2] > b[0] and b[3] > b[1]:
                    cx = (b[0] + b[2]) / 2.0
                    cy = (b[1] + b[3]) / 2.0
                    w = b[2] - b[0]
                    h = b[3] - b[1]
                    observations[fi] = (cx, cy, w, h, item)

        if len(observations) < 2:
            return [dict(f) for f in raw_ball_tracks[:total_frames]]

        # Reject isolated 1-point spikes that teleport away and immediately fail continuity
        sorted_fidxs = sorted(observations.keys())
        filtered_fidxs: List[int] = []
        for idx, curr_fi in enumerate(sorted_fidxs):
            c_cx, c_cy, _, _, _ = observations[curr_fi]
            ok_prev = False
            if filtered_fidxs:
                prev_fi = filtered_fidxs[-1]
                p_cx, p_cy, _, _, _ = observations[prev_fi]
                dt_p = max(1, curr_fi - prev_fi)
                if math.hypot(c_cx - p_cx, c_cy - p_cy) / dt_p <= self.max_physical_speed_px_per_frame:
                    ok_prev = True
            ok_next = False
            if idx + 1 < len(sorted_fidxs):
                next_fi = sorted_fidxs[idx + 1]
                n_cx, n_cy, _, _, _ = observations[next_fi]
                dt_n = max(1, next_fi - curr_fi)
                if math.hypot(n_cx - c_cx, n_cy - c_cy) / dt_n <= self.max_physical_speed_px_per_frame:
                    ok_next = True

            # An isolated false positive immediately after acquisition must not
            # discard the first valid endpoint. Require a reachable third sample.
            if not filtered_fidxs and not ok_next and idx + 2 < len(sorted_fidxs):
                later = sorted_fidxs[idx + 2]
                dt = later - curr_fi
                distance = math.hypot(observations[later][0] - c_cx, observations[later][1] - c_cy)
                ok_next = (dt <= self.max_dropout_gap and distance <= self.max_bridge_distance_px
                           and distance <= dt * self.max_physical_speed_px_per_frame)

            # Keep if kinematically connected on at least one side, OR high-conf standalone after long gap
            conf = float(observations[curr_fi][4].get("confidence", 0.6))
            long_gap_prev = (not filtered_fidxs) or ((curr_fi - filtered_fidxs[-1]) > self.max_dropout_gap)
            long_gap_next = (idx + 1 >= len(sorted_fidxs)) or ((sorted_fidxs[idx + 1] - curr_fi) > self.max_dropout_gap)
            if ok_prev or ok_next or (long_gap_prev and long_gap_next and conf >= 0.55):
                filtered_fidxs.append(curr_fi)

        if not filtered_fidxs:
            return [{} for _ in range(total_frames)]

        output_ball_tracks: List[Dict[int, Dict[str, Any]]] = [{} for _ in range(total_frames)]

        for i in range(len(filtered_fidxs) - 1):
            f_start = filtered_fidxs[i]
            f_end = filtered_fidxs[i + 1]
            gap = f_end - f_start

            p_start = observations[f_start]
            p_end = observations[f_end]

            w_start, h_start = p_start[2], p_start[3]
            base_meta = {k: v for k, v in p_start[4].items() if k != "bbox"}
            base_meta["interpolated"] = False
            output_ball_tracks[f_start][1] = {
                **base_meta,
                "bbox": [
                    round(p_start[0] - w_start / 2.0, 2),
                    round(p_start[1] - h_start / 2.0, 2),
                    round(p_start[0] + w_start / 2.0, 2),
                    round(p_start[1] + h_start / 2.0, 2),
                ],
            }

            if gap == 1:
                continue

            dist = math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1])
            gap_speed = dist / float(gap)

            # Strictly bridge ONLY genuine short kinematic dropouts — NEVER bridge across segment teleports!
            if (
                gap <= self.max_dropout_gap
                and gap_speed <= self.max_physical_speed_px_per_frame
                and dist <= self.max_bridge_distance_px
            ):
                t_span = np.arange(f_start + 1, f_end)
                alpha = (t_span - f_start) / float(gap)

                interp_x = (1.0 - alpha) * p_start[0] + alpha * p_end[0]
                interp_y = (1.0 - alpha) * p_start[1] + alpha * p_end[1]

                # Only apply subtle downward gravity sag when the ball is clearly airborne/fast
                if gap >= 4 and dist > 60.0:
                    sag_factor = 4.0 * alpha * (1.0 - alpha)
                    gravity_sag_px = min(14.0, 0.35 * (gap ** 1.4))
                    interp_y = interp_y + sag_factor * gravity_sag_px

                avg_w = (p_start[2] + p_end[2]) / 2.0
                avg_h = (p_start[3] + p_end[3]) / 2.0

                for fi, cx, cy in zip(t_span, interp_x, interp_y):
                    if 0 <= fi < total_frames:
                        output_ball_tracks[fi][1] = {
                            "bbox": [
                                round(float(cx - avg_w / 2.0), 2),
                                round(float(cy - avg_h / 2.0), 2),
                                round(float(cx + avg_w / 2.0), 2),
                                round(float(cy + avg_h / 2.0), 2),
                            ],
                            "interpolated": True,
                            "is_estimated": True,
                            "observation_source": "ballistic_interpolation",
                        }

        last_fi = filtered_fidxs[-1]
        p_last = observations[last_fi]
        last_meta = {k: v for k, v in p_last[4].items() if k != "bbox"}
        last_meta["interpolated"] = False
        output_ball_tracks[last_fi][1] = {
            **last_meta,
            "bbox": [
                round(p_last[0] - p_last[2] / 2.0, 2),
                round(p_last[1] - p_last[3] / 2.0, 2),
                round(p_last[0] + p_last[2] / 2.0, 2),
                round(p_last[1] + p_last[3] / 2.0, 2),
            ],
        }

        return smooth_ball_trajectory(output_ball_tracks)


def smooth_ball_trajectory(
    ball_tracks: List[Dict[int, Dict[str, Any]]],
    median_window: int = 5,
    min_outlier_px: float = 22.0,
    outlier_ball_diameters: float = 2.2,
    max_segment_step_px: float = 80.0,
    kernel: Tuple[float, ...] = (1.0, 2.0, 3.0, 2.0, 1.0),
) -> List[Dict[int, Dict[str, Any]]]:
    """
    Remove per-frame detector jitter from ball centres without lagging real kicks
    and without EVER smoothing across segment discontinuities.
    """
    n = len(ball_tracks)
    idxs = [
        i for i in range(n)
        if ball_tracks[i] and 1 in ball_tracks[i] and len(ball_tracks[i][1].get("bbox", [])) == 4
    ]
    if len(idxs) < 5:
        return ball_tracks

    def _center(fi: int) -> Tuple[float, float]:
        b = ball_tracks[fi][1]["bbox"]
        return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)

    # First remove isolated 1-frame spikes inside temporally contiguous runs BEFORE splitting by step size,
    # so a single-frame 70px detector spike gets snapped back rather than breaking the run in two.
    temporal_runs: List[List[int]] = [[idxs[0]]]
    for fi in idxs[1:]:
        if fi - temporal_runs[-1][-1] == 1:
            temporal_runs[-1].append(fi)
        else:
            temporal_runs.append([fi])

    runs: List[List[int]] = []
    for trun in temporal_runs:
        if len(trun) >= 5:
            boxes_t = np.array([ball_tracks[fi][1]["bbox"] for fi in trun], dtype=np.float64)
            cx_t = (boxes_t[:, 0] + boxes_t[:, 2]) * 0.5
            cy_t = (boxes_t[:, 1] + boxes_t[:, 3]) * 0.5
            sz_t = np.maximum(boxes_t[:, 2] - boxes_t[:, 0], boxes_t[:, 3] - boxes_t[:, 1])
            mcx_t = _running_median(cx_t, median_window)
            mcy_t = _running_median(cy_t, median_window)
            tol_t = np.maximum(min_outlier_px, outlier_ball_diameters * _running_median(sz_t, 9))
            dev_t = np.hypot(cx_t - mcx_t, cy_t - mcy_t)
            for j, fi in enumerate(trun):
                # Snap isolated spikes (where neighbors stay near median trend)
                if dev_t[j] > tol_t[j] and not ball_tracks[fi][1].get("interpolated", False):
                    bw = boxes_t[j, 2] - boxes_t[j, 0]
                    bh = boxes_t[j, 3] - boxes_t[j, 1]
                    ball_tracks[fi][1]["bbox"] = [
                        round(float(mcx_t[j] - bw * 0.5), 2),
                        round(float(mcy_t[j] - bh * 0.5), 2),
                        round(float(mcx_t[j] + bw * 0.5), 2),
                        round(float(mcy_t[j] + bh * 0.5), 2),
                    ]
                    ball_tracks[fi][1]["jitter_corrected"] = True

        # Now split on genuine sustained regime jumps (> max_segment_step_px) so separate segments never blur
        cur_sub = [trun[0]]
        for fi in trun[1:]:
            c0 = _center(cur_sub[-1])
            c1 = _center(fi)
            if math.hypot(c1[0] - c0[0], c1[1] - c0[1]) <= max_segment_step_px:
                cur_sub.append(fi)
            else:
                runs.append(cur_sub)
                cur_sub = [fi]
        runs.append(cur_sub)

    k = np.asarray(kernel, dtype=np.float64)
    k = k / k.sum()
    half = len(k) // 2

    for run in runs:
        if len(run) < 5:
            continue
        boxes = np.array([ball_tracks[fi][1]["bbox"] for fi in run], dtype=np.float64)
        cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
        cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
        w = _running_median(boxes[:, 2] - boxes[:, 0], 9)
        h = _running_median(boxes[:, 3] - boxes[:, 1], 9)
        measured = np.array([not ball_tracks[fi][1].get("interpolated", False) for fi in run])

        mcx = _running_median(cx, median_window)
        mcy = _running_median(cy, median_window)
        size = np.maximum(w, h)
        tol = np.maximum(min_outlier_px, outlier_ball_diameters * size)
        dev = np.hypot(cx - mcx, cy - mcy)
        spike = measured & (dev > tol)
        cx = np.where(spike, mcx, cx)
        cy = np.where(spike, mcy, cy)

        def _smooth(arr: np.ndarray) -> np.ndarray:
            padded = np.pad(arr, (half, half), mode="edge")
            return np.convolve(padded, k, mode="valid")

        scx, scy = _smooth(cx), _smooth(cy)
        for j, fi in enumerate(run):
            item = ball_tracks[fi][1]
            item["bbox"] = [
                round(float(scx[j] - w[j] / 2.0), 2),
                round(float(scy[j] - h[j] / 2.0), 2),
                round(float(scx[j] + w[j] / 2.0), 2),
                round(float(scy[j] + h[j] / 2.0), 2),
            ]
            if spike[j]:
                item["jitter_corrected"] = True
    return ball_tracks


def stabilize_pitch_ball_trajectory(
    tracks: Dict[str, Any],
    fps: float = 30.0,
    max_ball_speed_mps: float = 36.0,
) -> Dict[str, int]:
    """
    Stabilize 2D pitch/minimap ball coordinates (`position_transformed` & `position_minimap`):
    1. Reject 1-4 frame pitch-space excursion spikes (> max_ball_speed_mps) caused by
       homography jitter or airborne horizon proximity.
    2. Bridge airborne ground-projection explosions (where a lofted pass shoots the ground
       projection to the far touchline boundary y <= 2.5m and snaps back upon landing).
    3. Smooth continuous 2D ball segments with running median + zero-lag triangular kernel.
    """
    ball_list = tracks.get("ball")
    if not ball_list:
        return {"frames": 0, "spikes_removed": 0, "airborne_bridged": 0}

    fps_val = max(1.0, float(fps))
    pts: List[Tuple[int, float, float, str]] = []  # (fi, x_m, y_m, space_type)
    for fi, row in enumerate(ball_list):
        b = (row or {}).get(1)
        if not b:
            continue
        pt = b.get("position_transformed")
        if not pt or len(pt) != 2 or not (math.isfinite(pt[0]) and math.isfinite(pt[1])):
            continue
        # Detect coordinate convention: Soccana [0..120]x[0..70] vs FIFA [0..105]x[0..68]
        space = "metrology" if b.get("coordinate_space") == "single_view_metrology" else "soccana"
        pts.append((fi, float(pt[0]), float(pt[1]), space))

    if len(pts) < 4:
        return {"frames": len(pts), "spikes_removed": 0, "airborne_bridged": 0}

    # 1. Remove short pitch-space A -> B -> C spikes and far-touchline airborne saturation arcs
    spikes_removed = 0
    airborne_bridged = 0

    arr_f = [p[0] for p in pts]
    arr_x = [p[1] for p in pts]
    arr_y = [p[2] for p in pts]
    arr_sp = [p[3] for p in pts]

    # Bridge far-touchline saturation excursions (y clamped near <= 2.2m for <= 2.5s
    # when flanked by on-field ball positions y >= 8.0m)
    k = 0
    while k < len(arr_f):
        if arr_y[k] <= 2.2:
            j = k
            while j < len(arr_f) and arr_y[j] <= 3.0:
                j += 1
            if k > 0 and j < len(arr_f):
                f_pre, x_pre, y_pre = arr_f[k - 1], arr_x[k - 1], arr_y[k - 1]
                f_post, x_post, y_post = arr_f[j], arr_x[j], arr_y[j]
                dt_s = (f_post - f_pre) / fps_val
                if y_pre >= 7.5 and y_post >= 7.5 and 0 < dt_s <= 2.8:
                    chord_v = math.hypot(x_post - x_pre, y_post - y_pre) / dt_s
                    if chord_v <= max_ball_speed_mps:
                        for m_idx in range(k, j):
                            alpha = (arr_f[m_idx] - f_pre) / float(max(1, f_post - f_pre))
                            arr_x[m_idx] = x_pre + alpha * (x_post - x_pre)
                            arr_y[m_idx] = y_pre + alpha * (y_post - y_pre)
                            airborne_bridged += 1
            k = j
        else:
            k += 1

    # Iterative A -> B -> C velocity spike snapping
    for _ in range(3):
        changed = False
        for i in range(1, len(arr_f) - 1):
            dt1 = max(1, arr_f[i] - arr_f[i - 1]) / fps_val
            dt2 = max(1, arr_f[i + 1] - arr_f[i]) / fps_val
            dt_ac = max(1, arr_f[i + 1] - arr_f[i - 1]) / fps_val
            v1 = math.hypot(arr_x[i] - arr_x[i - 1], arr_y[i] - arr_y[i - 1]) / dt1
            v2 = math.hypot(arr_x[i + 1] - arr_x[i], arr_y[i + 1] - arr_y[i]) / dt2
            v_ac = math.hypot(arr_x[i + 1] - arr_x[i - 1], arr_y[i + 1] - arr_y[i - 1]) / dt_ac
            if dt_ac <= 1.2 and v1 > max_ball_speed_mps and v2 > max_ball_speed_mps and v_ac <= max_ball_speed_mps:
                alpha = (arr_f[i] - arr_f[i - 1]) / float(max(1, arr_f[i + 1] - arr_f[i - 1]))
                arr_x[i] = arr_x[i - 1] + alpha * (arr_x[i + 1] - arr_x[i - 1])
                arr_y[i] = arr_y[i - 1] + alpha * (arr_y[i + 1] - arr_y[i - 1])
                spikes_removed += 1
                changed = True
        if not changed:
            break

    # 2. Segment into physically continuous 2D ball runs and smooth each run
    seg_starts = [0]
    for i in range(1, len(arr_f)):
        df = arr_f[i] - arr_f[i - 1]
        dist_m = math.hypot(arr_x[i] - arr_x[i - 1], arr_y[i] - arr_y[i - 1])
        v_mps = dist_m / (max(1, df) / fps_val)
        if df > int(round(fps_val * 0.5)) or v_mps > (max_ball_speed_mps * 1.15) or dist_m > 12.0:
            seg_starts.append(i)
    seg_starts.append(len(arr_f))

    kern = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
    kern /= kern.sum()

    for s_idx, e_idx in zip(seg_starts[:-1], seg_starts[1:]):
        seg_len = e_idx - s_idx
        if seg_len < 3:
            continue
        xs = np.array(arr_x[s_idx:e_idx], dtype=np.float64)
        ys = np.array(arr_y[s_idx:e_idx], dtype=np.float64)
        if seg_len >= 5:
            xs = _running_median(xs, 5)
            ys = _running_median(ys, 5)
            xs = np.convolve(np.pad(xs, (2, 2), mode="edge"), kern, mode="valid")
            ys = np.convolve(np.pad(ys, (2, 2), mode="edge"), kern, mode="valid")

        for offset in range(seg_len):
            idx = s_idx + offset
            fi = arr_f[idx]
            xm = float(xs[offset])
            ym = float(ys[offset])
            b_entry = ball_list[fi][1]
            if arr_sp[idx] == "metrology":
                xm = float(np.clip(xm, 1.0, 104.0))
                ym = float(np.clip(ym, 1.0, 67.0))
                b_entry["position_transformed"] = [round(xm, 2), round(ym, 2)]
                b_entry["position_minimap"] = [round((xm + 7.5) * 100.0, 1), round((ym + 1.0) * 100.0, 1)]
            else:
                xm = float(np.clip(xm, 0.0, 120.0))
                ym = float(np.clip(ym, 0.0, 70.0))
                b_entry["position_transformed"] = [round(xm, 2), round(ym, 2)]
                b_entry["position_minimap"] = [round(xm * 100.0, 1), round(ym * 100.0, 1)]

    return {
        "frames": len(pts),
        "spikes_removed": spikes_removed,
        "airborne_bridged": airborne_bridged,
    }
