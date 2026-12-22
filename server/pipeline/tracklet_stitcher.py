"""
tracklet_stitcher.py — Post-ByteTrack Spatiotemporal & Appearance Tracklet Re-ID Stitcher

Reduces player identity fragmentation caused by strided detection (stride=3),
camera pans, and brief player-player occlusions by stitching non-overlapping
tracklets using constant-velocity spatial continuity, bounding-box scale
consistency, and CIE L*a*b* jersey color compatibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class _TrackletSummary:
    tid: int
    start_frame: int
    end_frame: int
    start_foot: Tuple[float, float]
    end_foot: Tuple[float, float]
    start_vel: Tuple[float, float]
    end_vel: Tuple[float, float]
    start_h: float
    end_h: float
    frame_count: int


def _extract_tracklet_summaries(
    players_tracks: List[Dict[int, Dict[str, Any]]],
) -> Dict[int, _TrackletSummary]:
    by_tid: Dict[int, List[Tuple[int, float, float, float]]] = {}
    for fi, row in enumerate(players_tracks):
        if not row:
            continue
        for tid, info in row.items():
            if not info or "bbox" not in info:
                continue
            b = info["bbox"]
            if len(b) != 4:
                continue
            bh = float(b[3] - b[1])
            if bh <= 1.0:
                continue
            fx = float(b[0] + b[2]) * 0.5
            fy = float(b[3])
            by_tid.setdefault(tid, []).append((fi, fx, fy, bh))

    summaries: Dict[int, _TrackletSummary] = {}
    for tid, obs in by_tid.items():
        if not obs:
            continue
        # Estimate initial and terminal velocities over up to 6 frames (damped)
        k_start = min(len(obs) - 1, 6)
        dt_s = max(1, obs[k_start][0] - obs[0][0])
        svx = (obs[k_start][1] - obs[0][1]) / dt_s if k_start > 0 else 0.0
        svy = (obs[k_start][2] - obs[0][2]) / dt_s if k_start > 0 else 0.0

        k_end = max(0, len(obs) - 1 - 6)
        dt_e = max(1, obs[-1][0] - obs[k_end][0])
        evx = (obs[-1][1] - obs[k_end][1]) / dt_e if k_end < len(obs) - 1 else 0.0
        evy = (obs[-1][2] - obs[k_end][2]) / dt_e if k_end < len(obs) - 1 else 0.0

        start_h = float(np.median([o[3] for o in obs[: min(5, len(obs))]]))
        end_h = float(np.median([o[3] for o in obs[max(0, len(obs) - 5) :]]))

        summaries[tid] = _TrackletSummary(
            tid=tid,
            start_frame=obs[0][0],
            end_frame=obs[-1][0],
            start_foot=(obs[0][1], obs[0][2]),
            end_foot=(obs[-1][1], obs[-1][2]),
            start_vel=(svx, svy),
            end_vel=(evx, evy),
            start_h=start_h,
            end_h=end_h,
            frame_count=len(obs),
        )
    return summaries


def stitch_fragmented_tracklets(
    tracks: dict,
    max_gap_frames: int = 45,
    max_interp_gap: int = 12,
    tracklet_lab_colors: Optional[Dict[int, np.ndarray]] = None,
    max_color_delta_e: float = 28.0,
    kit_teams: Optional[Dict[int, int]] = None,
) -> Dict[str, Any]:
    """
    Stitches fragmented non-overlapping player tracklets in-place.
    Uses Hungarian optimal assignment across spatiotemporal + Lab appearance costs.
    Never merges overlapping tracks or opposing-kit players when color info exists.
    """
    players_tracks = tracks.get("players")
    if not players_tracks:
        return {"ids_before": 0, "ids_after": 0, "merges_performed": 0, "id_mapping": {}}

    summaries = _extract_tracklet_summaries(players_tracks)
    ids_before = len(summaries)
    if ids_before < 2:
        return {"ids_before": ids_before, "ids_after": ids_before, "merges_performed": 0, "id_mapping": {}}

    tids = sorted(summaries.keys())
    n = len(tids)
    LARGE = 1e6
    cost = np.full((n, n), LARGE, dtype=np.float64)

    for i, tid_a in enumerate(tids):
        a = summaries[tid_a]
        lab_a = tracklet_lab_colors.get(tid_a) if tracklet_lab_colors else None
        for j, tid_b in enumerate(tids):
            if i == j:
                continue
            if (kit_teams and kit_teams.get(tid_a) in (1, 2)
                    and kit_teams.get(tid_b) in (1, 2)
                    and kit_teams[tid_a] != kit_teams[tid_b]):
                continue
            b = summaries[tid_b]
            gap = b.start_frame - a.end_frame
            if gap < 1 or gap > max_gap_frames:
                continue

            # Scale consistency check
            h_ratio = b.start_h / max(a.end_h, 1.0)
            if not (0.72 <= h_ratio <= 1.38):
                continue

            # Perceptual CIE Lab color consistency (prevents cross-team merges during tackles)
            color_cost = 0.0
            if lab_a is not None and tracklet_lab_colors is not None:
                lab_b = tracklet_lab_colors.get(tid_b)
                if lab_b is not None:
                    de = float(np.linalg.norm(np.asarray(lab_a, dtype=np.float64) - np.asarray(lab_b, dtype=np.float64)))
                    if de > max_color_delta_e:
                        continue
                    color_cost = (de / max_color_delta_e) * 0.8

            # Spatial proximity: compare both constant-velocity prediction and static endpoint
            eff_dt = min(float(gap), 10.0) * 0.6
            pred_x = a.end_foot[0] + a.end_vel[0] * eff_dt
            pred_y = a.end_foot[1] + a.end_vel[1] * eff_dt
            d_pred = math.hypot(b.start_foot[0] - pred_x, b.start_foot[1] - pred_y)
            d_raw = math.hypot(b.start_foot[0] - a.end_foot[0], b.start_foot[1] - a.end_foot[1])
            d_eff = min(d_pred, d_raw)

            ref_h = max(0.5 * (a.end_h + b.start_h), 20.0)
            d_norm = d_eff / ref_h
            max_reach_norm = min(3.2, 0.75 + 0.08 * gap)
            if d_norm > max_reach_norm:
                continue

            scale_cost = abs(1.0 - h_ratio) * 1.2
            gap_cost = (gap / float(max_gap_frames)) * 0.4
            cost[i, j] = d_norm + scale_cost + gap_cost + color_cost

    row_ind, col_ind = linear_sum_assignment(cost)

    # Resolve chains A -> B -> C with union-find, ensuring strict non-overlap on merged chains
    # First collect valid directed edges sorted by ascending cost
    edges: List[Tuple[float, int, int]] = []
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < LARGE * 0.5:
            edges.append((float(cost[r, c]), tids[r], tids[c]))
    edges.sort(key=lambda item: item[0])

    parent = {tid: tid for tid in tids}
    # Track occupied frame spans per chain root so chained merges never overlap
    chain_frames: Dict[int, set] = {}
    for fi, row in enumerate(players_tracks):
        for tid in (row or {}):
            if tid in summaries:
                chain_frames.setdefault(tid, set()).add(fi)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    chain_team = {tid: team for tid, team in (kit_teams or {}).items() if team in (1, 2)}
    merges = 0
    for _, tid_a, tid_b in edges:
        ra, rb = find(tid_a), find(tid_b)
        if ra == rb:
            continue
        # Keep the earlier-starting track ID as canonical root
        if summaries[rb].start_frame < summaries[ra].start_frame:
            ra, rb = rb, ra
        if ra in chain_team and rb in chain_team and chain_team[ra] != chain_team[rb]:
            continue
        if chain_frames[ra].isdisjoint(chain_frames[rb]):
            if rb in chain_team:
                chain_team[ra] = chain_team[rb]
            parent[rb] = ra
            chain_frames[ra].update(chain_frames[rb])
            merges += 1

    if merges == 0:
        return {"ids_before": ids_before, "ids_after": ids_before, "merges_performed": 0, "id_mapping": {}}

    id_mapping = {tid: find(tid) for tid in tids}

    # Rewrite tracks["players"] with canonical IDs
    for fi, row in enumerate(players_tracks):
        if not row:
            continue
        new_row: Dict[int, Dict[str, Any]] = {}
        for tid, info in row.items():
            canon = id_mapping.get(tid, tid)
            if canon not in new_row:
                entry = dict(info)
                entry["track_id"] = int(canon)
                new_row[canon] = entry
        players_tracks[fi] = new_row

    # Interpolate short bridged gaps between stitched segments
    if max_interp_gap > 0:
        canon_obs: Dict[int, List[Tuple[int, np.ndarray, Dict[str, Any]]]] = {}
        for fi, row in enumerate(players_tracks):
            for tid, info in row.items():
                b = info.get("bbox")
                if b and len(b) == 4:
                    canon_obs.setdefault(tid, []).append((fi, np.asarray(b, dtype=np.float64), info))

        for tid, pts in canon_obs.items():
            for (f_left, b_left, meta), (f_right, b_right, _) in zip(pts, pts[1:]):
                gap = f_right - f_left
                if 1 < gap <= max_interp_gap:
                    for fi in range(f_left + 1, f_right):
                        if tid in players_tracks[fi]:
                            continue
                        alpha = (fi - f_left) / float(gap)
                        box = b_left + (b_right - b_left) * alpha
                        entry = {
                            k: v for k, v in meta.items()
                            if k in ("class_id", "team", "team_color")
                        }
                        entry.update(
                            bbox=np.round(box, 2).tolist(),
                            position=(int((box[0] + box[2]) / 2), int(box[3])),
                            interpolated=True,
                            track_id=int(tid),
                            observation_source="tracklet_stitch_interpolation",
                        )
                        players_tracks[fi][tid] = entry

    ids_after = len(set(id_mapping.values()))
    return {
        "ids_before": ids_before,
        "ids_after": ids_after,
        "merges_performed": merges,
        "id_mapping": id_mapping,
    }
