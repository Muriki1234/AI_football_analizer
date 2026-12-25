"""
Coach Intelligence & Role-Aware Team Refinement.

1. `refine_referee_and_goalkeeper_teams`:
   - Excludes detected referees (`is_referee` or mid-pitch color outliers) from
     Team 1 / Team 2 assignment (`team = 0`, `role = "referee"`).
   - Assigns goalkeepers (`is_goalkeeper` or penalty-box color outliers) to the
     team defending their goal half rather than guessing by jersey color distance.

2. `compute_coach_review_package`:
   - Team Shape & Compactness (defensive line height, vertical length, width,
     block classification: high_press / mid_block / low_block).
   - Attacking Thirds & Channels (defensive/middle/attacking third & left/center/right).
   - Auto-Tagged Coach Clips (turnovers with danger-zone tags, target player
     touches, sprint bursts, penalty-box entries) for one-click video review.
   - Actionable Training Focus recommendations linking match telemetry to
     mid-week training drills.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
BOX_DEPTH_M = 16.5
BOX_Y_MIN_M = 13.84
BOX_Y_MAX_M = 54.16


def _extract_pitch_xy(info: dict) -> Optional[Tuple[float, float]]:
    """Extract canonical (x_m, y_m) in [0..105] x [0..68] when present and valid."""
    pos = info.get("position_transformed")
    if pos is None or len(pos) < 2:
        return None
    try:
        x, y = float(pos[0]), float(pos[1])
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    if -5.0 <= x <= PITCH_LENGTH_M + 5.0 and -5.0 <= y <= PITCH_WIDTH_M + 5.0:
        return (
            float(np.clip(x, 0.0, PITCH_LENGTH_M)),
            float(np.clip(y, 0.0, PITCH_WIDTH_M)),
        )
    return None


def _extract_bbox_cx(info: dict) -> Optional[float]:
    bbox = info.get("bbox")
    if not bbox or len(bbox) < 4:
        return None
    try:
        return 0.5 * (float(bbox[0]) + float(bbox[2]))
    except (TypeError, ValueError):
        return None


def _infer_team_defending_sides(
    tracks_players: Sequence[dict],
    player_final_team: Dict[int, int],
    exclude_ids: set,
) -> Tuple[int, int, bool]:
    """
    Determine which team defends the left goal (x ~ 0) vs right goal (x ~ 105).
    Returns (left_defending_team, right_defending_team, used_pitch_coords).
    """
    pitch_xs: Dict[int, List[float]] = {1: [], 2: []}
    img_xs: Dict[int, List[float]] = {1: [], 2: []}

    for frame_players in tracks_players:
        if not frame_players:
            continue
        for pid, info in frame_players.items():
            if not info or pid in exclude_ids:
                continue
            tid = player_final_team.get(pid)
            if tid not in (1, 2):
                continue
            xy = _extract_pitch_xy(info)
            if xy is not None:
                pitch_xs[tid].append(xy[0])
            cx = _extract_bbox_cx(info)
            if cx is not None:
                img_xs[tid].append(cx)

    if len(pitch_xs[1]) >= 5 and len(pitch_xs[2]) >= 5:
        m1 = float(np.median(pitch_xs[1]))
        m2 = float(np.median(pitch_xs[2]))
        if m1 <= m2:
            return 1, 2, True
        return 2, 1, True

    if len(img_xs[1]) >= 5 and len(img_xs[2]) >= 5:
        m1 = float(np.median(img_xs[1]))
        m2 = float(np.median(img_xs[2]))
        if m1 <= m2:
            return 1, 2, False
        return 2, 1, False

    return 1, 2, False


def refine_referee_and_goalkeeper_teams(
    tracks: dict,
    player_final_team: Dict[int, int],
    team_classifier: Any = None,
    frame_w: float = 1920.0,
) -> Dict[str, Any]:
    """
    Mutates `player_final_team` in-place to:
      1) Set referees (color-outlier dark/neutral or mid-pitch outlier) to team 0.
      2) Assign goalkeepers (color-outlier near either goal) to the team defending
         that half of the pitch.
    Also records `tracks["player_roles"] = {pid: "referee" | "goalkeeper"}`.
    """
    players_list = tracks.get("players") or []
    assignments = getattr(team_classifier, "team_assignments", None) or {}
    if not players_list or not assignments:
        return {
            "referees_excluded": 0,
            "goalkeepers_assigned": 0,
            "left_defending_team": 1,
            "right_defending_team": 2,
        }

    # Gather spatial statistics per tracklet
    pitch_x_by_pid: Dict[int, List[float]] = defaultdict(list)
    img_cx_by_pid: Dict[int, List[float]] = defaultdict(list)
    for frame_players in players_list:
        if not frame_players:
            continue
        for pid, info in frame_players.items():
            if not info:
                continue
            xy = _extract_pitch_xy(info)
            if xy is not None:
                pitch_x_by_pid[pid].append(xy[0])
            cx = _extract_bbox_cx(info)
            if cx is not None:
                img_cx_by_pid[pid].append(cx)

    outlier_ids = {
        pid
        for pid, meta in assignments.items()
        if isinstance(meta, dict) and (meta.get("is_referee") or meta.get("is_goalkeeper"))
    }
    left_team, right_team, has_pitch = _infer_team_defending_sides(
        players_list, player_final_team, exclude_ids=outlier_ids
    )

    roles: Dict[int, str] = {}
    referees_excluded = 0
    goalkeepers_assigned = 0

    for pid in outlier_ids:
        meta = assignments.get(pid) or {}
        is_ref_flag = bool(meta.get("is_referee"))
        is_gk_flag = bool(meta.get("is_goalkeeper"))

        pxs = pitch_x_by_pid.get(pid) or []
        cxs = img_cx_by_pid.get(pid) or []

        near_left_goal = False
        near_right_goal = False
        in_midfield_only = False

        if len(pxs) >= 2:
            med_x = float(np.median(pxs))
            if med_x <= 24.0:
                near_left_goal = True
            elif med_x >= (PITCH_LENGTH_M - 24.0):
                near_right_goal = True
            else:
                mid_frac = sum(1 for x in pxs if 24.0 < x < (PITCH_LENGTH_M - 24.0)) / float(len(pxs))
                in_midfield_only = mid_frac >= 0.75
        elif len(cxs) >= 2 and frame_w > 0:
            med_norm = float(np.median(cxs)) / float(frame_w)
            if med_norm <= 0.18:
                near_left_goal = True
            elif med_norm >= 0.82:
                near_right_goal = True
            elif 0.25 <= med_norm <= 0.75:
                in_midfield_only = True

        # Decision priority:
        # 1) Near left/right goal -> Goalkeeper belonging to the defending team of that half
        #    (even if GK wears dark/black kit that triggered is_ref_flag).
        # 2) Explicit referee flag or mid-pitch color outlier -> Referee (team 0).
        if near_left_goal:
            player_final_team[pid] = left_team
            roles[pid] = "goalkeeper"
            goalkeepers_assigned += 1
        elif near_right_goal:
            player_final_team[pid] = right_team
            roles[pid] = "goalkeeper"
            goalkeepers_assigned += 1
        elif is_ref_flag or (is_gk_flag and in_midfield_only):
            player_final_team[pid] = 0
            roles[pid] = "referee"
            referees_excluded += 1

    tracks["player_roles"] = roles
    return {
        "referees_excluded": referees_excluded,
        "goalkeepers_assigned": goalkeepers_assigned,
        "left_defending_team": left_team,
        "right_defending_team": right_team,
        "used_pitch_coords": has_pitch,
    }


def _classify_block_height(def_line_m: float) -> Tuple[str, str, str]:
    if def_line_m >= 40.0:
        return "high_press", "高位逼抢防线", "High Press"
    if def_line_m >= 26.0:
        return "mid_block", "中位阵型防线", "Mid Block"
    return "low_block", "低位收缩防线", "Low Block"


def _zone_label_for_team(x_m: float, team: int, left_defending_team: int) -> Tuple[str, str, str]:
    """Return (third_key, zh_label, en_label) oriented to `team`'s attacking direction."""
    progress = x_m if team == left_defending_team else (PITCH_LENGTH_M - x_m)
    if progress < PITCH_LENGTH_M / 3.0:
        return "defensive", "后场危险区", "Defensive Third"
    if progress < 2.0 * PITCH_LENGTH_M / 3.0:
        return "middle", "中场争夺区", "Middle Third"
    return "attacking", "前场进攻三区", "Final Third"


def compute_coach_review_package(
    tracks: dict,
    tracked_bboxes: dict,
    team_control: Sequence[int],
    fps: float,
    segments: Optional[List[dict]] = None,
    target_positions: Optional[Dict[int, Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """
    Compute coach-ready tactical review package:
      - team_shape: defensive line height, vertical compactness, width, centroid per team
      - attacking_zones: thirds & left/center/right channels per team
      - coach_clips: clickable timestamped playlist (turnovers, player touches, sprints, box entries)
      - training_focus: 1-3 concrete drill/coaching takeaways tied to the match numbers
    """
    fps = max(1.0, float(fps or 25.0))
    players_list = tracks.get("players") or []
    ball_list = tracks.get("ball") or []
    total_frames = len(players_list)
    if total_frames == 0:
        return {
            "team_shape": None,
            "attacking_zones": None,
            "coach_clips": [],
            "training_focus": [],
        }

    match_types = {"match", "full_match", "first_half", "second_half"}
    if segments and any(s.get("type") in match_types for s in segments):
        ranges = [
            (max(0, int(s["start_frame"])), min(total_frames, int(s["end_frame"])))
            for s in segments
            if s.get("type") in match_types
        ]
    else:
        ranges = [(0, total_frames)]

    roles = tracks.get("player_roles") or {}
    # Determine defending sides from outfield players
    player_team_map: Dict[int, int] = {}
    for a, b in ranges:
        for i in range(a, b, max(1, int(fps // 2))):
            for pid, info in (players_list[i] or {}).items():
                t = info.get("team")
                if t in (1, 2):
                    player_team_map[pid] = t
    exclude_for_sides = {pid for pid, r in roles.items() if r in ("goalkeeper", "referee")}
    left_team, right_team, _ = _infer_team_defending_sides(
        players_list, player_team_map, exclude_ids=exclude_for_sides
    )

    # ── 1. Team Shape & Compactness (sampled at ~2 Hz for speed) ──
    shape_stride = max(1, int(round(fps / 2.0)))
    shape_samples: Dict[int, Dict[str, List[float]]] = {
        1: {"def_line": [], "length": [], "width": [], "cx": [], "cy": []},
        2: {"def_line": [], "length": [], "width": [], "cx": [], "cy": []},
    }
    for a, b in ranges:
        for i in range(a, b, shape_stride):
            pdict = players_list[i] or {}
            by_team_x: Dict[int, List[float]] = {1: [], 2: []}
            by_team_y: Dict[int, List[float]] = {1: [], 2: []}
            for pid, info in pdict.items():
                if roles.get(pid) in ("goalkeeper", "referee"):
                    continue
                t = info.get("team")
                if t not in (1, 2):
                    continue
                xy = _extract_pitch_xy(info)
                if xy is None:
                    continue
                # Also exclude extreme goalmouth GK positions (<6m from goal) if untagged
                if xy[0] < 6.0 or xy[0] > (PITCH_LENGTH_M - 6.0):
                    continue
                by_team_x[t].append(xy[0])
                by_team_y[t].append(xy[1])
            for t in (1, 2):
                xs, ys = by_team_x[t], by_team_y[t]
                if len(xs) < 4:
                    continue
                xs_arr = np.asarray(xs, dtype=float)
                ys_arr = np.asarray(ys, dtype=float)
                p10_x, p90_x = float(np.percentile(xs_arr, 10)), float(np.percentile(xs_arr, 90))
                p10_y, p90_y = float(np.percentile(ys_arr, 10)), float(np.percentile(ys_arr, 90))
                # Defensive line distance from own goal
                def_line = p10_x if t == left_team else (PITCH_LENGTH_M - p90_x)
                shape_samples[t]["def_line"].append(def_line)
                shape_samples[t]["length"].append(max(0.0, p90_x - p10_x))
                shape_samples[t]["width"].append(max(0.0, p90_y - p10_y))
                shape_samples[t]["cx"].append(float(np.mean(xs_arr)))
                shape_samples[t]["cy"].append(float(np.mean(ys_arr)))

    team_shape: Dict[str, Any] = {}
    for t in (1, 2):
        s = shape_samples[t]
        if len(s["def_line"]) >= 3:
            def_m = round(float(np.median(s["def_line"])), 1)
            len_m = round(float(np.median(s["length"])), 1)
            wid_m = round(float(np.median(s["width"])), 1)
            blk_key, blk_zh, blk_en = _classify_block_height(def_m)
            team_shape[f"team{t}"] = {
                "defensive_line_m": def_m,
                "compactness_length_m": len_m,
                "width_m": wid_m,
                "avg_centroid_m": [round(float(np.mean(s["cx"])), 1), round(float(np.mean(s["cy"])), 1)],
                "block_style": blk_key,
                "block_label_zh": blk_zh,
                "block_label_en": blk_en,
                "samples": len(s["def_line"]),
            }

    # ── 2. Attacking Thirds & Channels + Ball 2D helper ──
    thirds_counts = {1: {"defensive": 0, "middle": 0, "attacking": 0}, 2: {"defensive": 0, "middle": 0, "attacking": 0}}
    channel_counts = {1: {"left": 0, "center": 0, "right": 0}, 2: {"left": 0, "center": 0, "right": 0}}
    ball_xy_cache: Dict[int, Tuple[float, float]] = {}

    for a, b in ranges:
        for i in range(a, min(b, len(ball_list))):
            binfo = (ball_list[i] or {}).get(1) or {}
            bxy = _extract_pitch_xy(binfo)
            if bxy is None:
                continue
            ball_xy_cache[i] = bxy
            ctrl = int(team_control[i]) if i < len(team_control) else 0
            if ctrl in (1, 2):
                third_key, _, _ = _zone_label_for_team(bxy[0], ctrl, left_team)
                thirds_counts[ctrl][third_key] += 1
                # Channel oriented to attacking direction (left wing vs right wing)
                rel_y = bxy[1] if ctrl == left_team else (PITCH_WIDTH_M - bxy[1])
                if rel_y < PITCH_WIDTH_M / 3.0:
                    channel_counts[ctrl]["left"] += 1
                elif rel_y < 2.0 * PITCH_WIDTH_M / 3.0:
                    channel_counts[ctrl]["center"] += 1
                else:
                    channel_counts[ctrl]["right"] += 1

    attacking_zones: Dict[str, Any] = {}
    for t in (1, 2):
        tot_z = sum(thirds_counts[t].values())
        if tot_z >= 5:
            attacking_zones[f"team{t}"] = {
                "thirds_pct": {k: round(100.0 * v / tot_z, 1) for k, v in thirds_counts[t].items()},
                "channels_pct": {k: round(100.0 * v / tot_z, 1) for k, v in channel_counts[t].items()},
                "samples": tot_z,
            }

    # ── 3. Auto-Tagged Coach Review Clips ──
    clips: List[Dict[str, Any]] = []
    max_sec = total_frames / fps

    def _add_clip(
        clip_type: str,
        t_sec: float,
        pre_s: float,
        post_s: float,
        team: int,
        title_zh: str,
        title_en: str,
        detail_zh: str,
        detail_en: str,
        priority: int = 2,
    ):
        clips.append({
            "id": f"{clip_type}_{int(round(t_sec * 10))}",
            "type": clip_type,
            "timestamp_sec": round(t_sec, 1),
            "start_sec": round(max(0.0, t_sec - pre_s), 1),
            "end_sec": round(min(max_sec, t_sec + post_s), 1),
            "team": team,
            "title_zh": title_zh,
            "title_en": title_en,
            "detail_zh": detail_zh,
            "detail_en": detail_en,
            "_priority": priority,
        })

    # 3a. Turnovers (team_control switches)
    last_turnover_s = -99.0
    def_third_turnovers = {1: 0, 2: 0}
    prev_team = 0
    for a, b in ranges:
        for i in range(a, min(b, len(team_control))):
            cur = int(team_control[i])
            if cur in (1, 2) and prev_team in (1, 2) and cur != prev_team:
                t_sec = i / fps
                if t_sec - last_turnover_s >= 4.0:
                    bxy = ball_xy_cache.get(i)
                    zone_zh, zone_en = "球权转换", "Possession turnover"
                    prio = 2
                    if bxy is not None:
                        zkey, z_zh, z_en = _zone_label_for_team(bxy[0], prev_team, left_team)
                        if zkey == "defensive":
                            def_third_turnovers[prev_team] += 1
                            zone_zh = f"{prev_team}队后场危险区丢球"
                            zone_en = f"Team {prev_team} defensive-third turnover"
                            prio = 1
                        else:
                            zone_zh = f"{cur}队在{z_zh}夺回球权"
                            zone_en = f"Team {cur} won ball in {z_en.lower()}"
                    _add_clip(
                        "turnover", t_sec, 3.0, 5.0, cur,
                        f"球权转换 · {cur}队得球",
                        f"Turnover · Team {cur}",
                        zone_zh, zone_en, priority=prio,
                    )
                    last_turnover_s = t_sec
            if cur in (1, 2):
                prev_team = cur

    # 3b. Target Player Touches (merged contiguous has_ball runs)
    touch_frames: List[int] = []
    for a, b in ranges:
        for i in range(a, b):
            if i not in tracked_bboxes:
                continue
            sx, sy, sw, sh = tracked_bboxes[i]
            scx, scy = sx + sw * 0.5, sy + sh * 0.5
            best_p = None
            best_d = 1e9
            for info in (players_list[i] or {}).values():
                bb = info.get("bbox")
                if not bb or len(bb) < 4:
                    continue
                d = ((0.5 * (bb[0] + bb[2]) - scx) ** 2 + (0.5 * (bb[1] + bb[3]) - scy) ** 2) ** 0.5
                if d < best_d:
                    best_d = d
                    best_p = info
            if best_p is not None and best_d <= max(sw, sh) * 1.2 and best_p.get("has_ball"):
                touch_frames.append(i)

    if touch_frames:
        run_start = touch_frames[0]
        run_end = touch_frames[0]
        touch_runs: List[Tuple[int, int]] = []
        gap_max = int(round(fps * 2.5))
        for f in touch_frames[1:]:
            if f - run_end <= gap_max:
                run_end = f
            else:
                touch_runs.append((run_start, run_end))
                run_start = run_end = f
        touch_runs.append((run_start, run_end))
        for r_idx, (rs, re) in enumerate(touch_runs, 1):
            t_sec = rs / fps
            dur = max(0.4, (re - rs + 1) / fps)
            _add_clip(
                "player_touch", t_sec, 3.0, max(4.0, dur + 2.0), 0,
                f"目标球员触球 #{r_idx}",
                f"Player Touch #{r_idx}",
                f"持球约 {dur:.1f} 秒，建议观察接球前观察与出球选择",
                f"~{dur:.1f}s on ball — review scan & release decision",
                priority=1,
            )

    # 3c. Target Player Sprint Bursts (from target_positions if available)
    if target_positions and len(target_positions) >= int(fps):
        sorted_f = sorted(f for f in target_positions.keys() if any(a <= f < b for a, b in ranges))
        last_sprint_s = -99.0
        win = max(3, int(round(fps * 0.5)))
        for idx in range(win, len(sorted_f)):
            f0, f1 = sorted_f[idx - win], sorted_f[idx]
            dt = (f1 - f0) / fps
            if dt <= 0.25 or dt > 1.2:
                continue
            p0, p1 = target_positions[f0], target_positions[f1]
            dist = ((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2) ** 0.5
            kmh = (dist / dt) * 3.6
            if 19.5 <= kmh <= 36.0:
                t_sec = f0 / fps
                if t_sec - last_sprint_s >= 6.0:
                    _add_clip(
                        "sprint_burst", t_sec, 2.0, 4.5, 0,
                        f"高速冲刺 · {kmh:.1f} km/h",
                        f"Sprint Burst · {kmh:.1f} km/h",
                        "目标球员触发高强度冲刺跑位",
                        "High-intensity sprint run by tracked player",
                        priority=2,
                    )
                    last_sprint_s = t_sec

    # 3d. Penalty-Box Entries
    last_box_s = -99.0
    in_box_prev = False
    for a, b in ranges:
        for i in range(a, b):
            bxy = ball_xy_cache.get(i)
            if bxy is None:
                continue
            in_left_box = bxy[0] <= BOX_DEPTH_M and BOX_Y_MIN_M <= bxy[1] <= BOX_Y_MAX_M
            in_right_box = bxy[0] >= (PITCH_LENGTH_M - BOX_DEPTH_M) and BOX_Y_MIN_M <= bxy[1] <= BOX_Y_MAX_M
            in_box = in_left_box or in_right_box
            if in_box and not in_box_prev:
                t_sec = i / fps
                if t_sec - last_box_s >= 6.0:
                    atk_team = right_team if in_left_box else left_team
                    _add_clip(
                        "box_entry", t_sec, 3.5, 4.5, atk_team,
                        f"进入禁区威胁 · {atk_team}队进攻",
                        f"Box Entry · Team {atk_team}",
                        "足球推进至 18 码禁区内，关键攻防回合",
                        "Ball entered the 18-yard box — key attacking sequence",
                        priority=1,
                    )
                    last_box_s = t_sec
            in_box_prev = in_box

    # Keep top 40 clips prioritized by importance, then sorted chronologically
    clips.sort(key=lambda c: (c["_priority"], c["timestamp_sec"]))
    clips = clips[:40]
    clips.sort(key=lambda c: c["timestamp_sec"])
    for c in clips:
        c.pop("_priority", None)

    # ── 4. Actionable Training Focus (Match -> Training Ground link) ──
    training_focus: List[Dict[str, str]] = []
    for t in (1, 2):
        ts = team_shape.get(f"team{t}")
        if ts and ts["compactness_length_m"] > 38.0:
            training_focus.append({
                "category": "compactness",
                "title_zh": f"{t}队阵型纵深偏长（{ts['compactness_length_m']}m）",
                "title_en": f"Team {t} vertically stretched ({ts['compactness_length_m']}m)",
                "drill_zh": "建议在周中训练加入「三条线整体前压/回撤」半场 8v8，要求后卫线与锋线间距保持在 30–35 米以内。",
                "drill_en": "Run an 8v8 compactness game keeping back-to-front distance within 30–35m on ball transitions.",
            })
        if def_third_turnovers[t] >= 2:
            training_focus.append({
                "category": "build_up",
                "title_zh": f"{t}队后场危险区丢球 {def_third_turnovers[t]} 次",
                "title_en": f"Team {t}: {def_third_turnovers[t]} defensive-third turnovers",
                "drill_zh": "建议安排后场出球抗压小场对抗（4v4+2 中立接应人），强化受压时向边路/第三人出球。",
                "drill_en": "Schedule a 4v4+2 build-up under pressure drill focusing on third-man outlets.",
            })
        az = attacking_zones.get(f"team{t}")
        if az:
            ch = az["channels_pct"]
            if ch.get("left", 0) >= 52.0 or ch.get("right", 0) >= 52.0:
                heavy_zh = "左路" if ch.get("left", 0) >= 52.0 else "右路"
                weak_zh = "右路" if heavy_zh == "左路" else "左路"
                heavy_en = "left" if ch.get("left", 0) >= 52.0 else "right"
                weak_en = "right" if heavy_en == "left" else "left"
                pct = max(ch.get("left", 0), ch.get("right", 0))
                training_focus.append({
                    "category": "width",
                    "title_zh": f"{t}队进攻集中在{heavy_zh}（{pct:.0f}%）",
                    "title_en": f"Team {t} attacks heavily down the {heavy_en} ({pct:.0f}%)",
                    "drill_zh": f"建议加入「弱侧大范围转移」训练（3区限定触球），提高向{weak_zh}空当调度频率。",
                    "drill_en": f"Add a 3-zone switching-play SSG to reward quick switches to the weak {weak_en} flank.",
                })

    # ── 5. Player Positioning & Personal Review Profile (Player Mode) ──
    player_profile: Optional[Dict[str, Any]] = None
    has_target_input = bool(tracked_bboxes) or bool(target_positions)
    if has_target_input:
        player_pts: List[Tuple[float, float]] = []
        team_votes: Dict[int, int] = {1: 0, 2: 0}
        sample_step = max(1, int(round(fps / 3.0)))

        for a, b in ranges:
            for i in range(a, b):
                matched_info = None
                if i in tracked_bboxes:
                    sx, sy, sw, sh = tracked_bboxes[i]
                    scx, scy = sx + sw * 0.5, sy + sh * 0.5
                    best_d = 1e9
                    for info in (players_list[i] or {}).values():
                        bb = info.get("bbox")
                        if not bb or len(bb) < 4:
                            continue
                        d = ((0.5 * (bb[0] + bb[2]) - scx) ** 2 + (0.5 * (bb[1] + bb[3]) - scy) ** 2) ** 0.5
                        if d < best_d:
                            best_d = d
                            matched_info = info
                    if matched_info is not None and best_d <= max(sw, sh) * 1.2:
                        mt = matched_info.get("team")
                        if mt in (1, 2):
                            team_votes[mt] += 1
                    else:
                        matched_info = None

                if (i - a) % sample_step != 0:
                    continue
                xy = None
                if target_positions and i in target_positions:
                    tp = target_positions[i]
                    if tp is not None and len(tp) >= 2:
                        try:
                            tx, ty = float(tp[0]), float(tp[1])
                            if np.isfinite(tx) and np.isfinite(ty) and -5.0 <= tx <= PITCH_LENGTH_M + 5.0 and -5.0 <= ty <= PITCH_WIDTH_M + 5.0:
                                xy = (
                                    float(np.clip(tx, 0.0, PITCH_LENGTH_M)),
                                    float(np.clip(ty, 0.0, PITCH_WIDTH_M)),
                                )
                        except (TypeError, ValueError):
                            xy = None
                if xy is None and matched_info is not None:
                    xy = _extract_pitch_xy(matched_info)
                if xy is not None:
                    player_pts.append(xy)

        if team_votes[1] > 0 or team_votes[2] > 0:
            player_team = 1 if team_votes[1] >= team_votes[2] else 2
        else:
            player_team = left_team

        touches_count = sum(1 for c in clips if c.get("type") == "player_touch")
        sprints_count = sum(1 for c in clips if c.get("type") == "sprint_burst")

        p_thirds = {"defensive": 0, "middle": 0, "attacking": 0}
        p_channels = {"left": 0, "center": 0, "right": 0}
        avg_pos = None
        if player_pts:
            pts_arr = np.asarray(player_pts, dtype=float)
            avg_pos = [round(float(np.mean(pts_arr[:, 0])), 1), round(float(np.mean(pts_arr[:, 1])), 1)]
            for px, py in player_pts:
                zkey, _, _ = _zone_label_for_team(px, player_team, left_team)
                p_thirds[zkey] += 1
                rel_y = py if player_team == left_team else (PITCH_WIDTH_M - py)
                if rel_y < PITCH_WIDTH_M / 3.0:
                    p_channels["left"] += 1
                elif rel_y < 2.0 * PITCH_WIDTH_M / 3.0:
                    p_channels["center"] += 1
                else:
                    p_channels["right"] += 1
            n_pts = float(len(player_pts))
            thirds_pct = {k: round(100.0 * v / n_pts, 1) for k, v in p_thirds.items()}
            channels_pct = {k: round(100.0 * v / n_pts, 1) for k, v in p_channels.items()}
        else:
            thirds_pct = None
            channels_pct = None

        positioning_feedback: List[Dict[str, str]] = []
        if thirds_pct:
            if thirds_pct["attacking"] >= 50.0:
                positioning_feedback.append({
                    "title_zh": f"前场站位积极（{thirds_pct['attacking']:.0f}% 在进攻三区）",
                    "title_en": f"Aggressive final-third presence ({thirds_pct['attacking']:.0f}%)",
                    "tip_zh": "你在前场投入度很高，建议回看丢球瞬间是否及时反抢或快速退回中场防守位置。",
                    "tip_en": "Strong attacking occupancy — review clips right after turnovers to check counter-press and recovery runs.",
                })
            elif thirds_pct["defensive"] >= 55.0:
                positioning_feedback.append({
                    "title_zh": f"活动重心偏深（{thirds_pct['defensive']:.0f}% 在后场）",
                    "title_en": f"Deep average positioning ({thirds_pct['defensive']:.0f}% in defensive third)",
                    "tip_zh": "本场更多在后场防守/出球，建议检查我方持球时是否有前插接应与拉大纵向空间的机会。",
                    "tip_en": "Most play stayed deep — check clips for chances to step higher and support build-up when your team wins the ball.",
                })
            else:
                positioning_feedback.append({
                    "title_zh": f"攻防衔接均衡（中场占 {thirds_pct['middle']:.0f}%）",
                    "title_en": f"Balanced box-to-box positioning ({thirds_pct['middle']:.0f}% middle third)",
                    "tip_zh": "活动范围覆盖中场枢纽区，重点复盘接球前观察肩后动作及第一脚向前出球选择。",
                    "tip_en": "Good central coverage — focus clip review on pre-receive scanning and first forward passing options.",
                })
        if channels_pct:
            top_ch = max(channels_pct, key=lambda k: channels_pct[k])
            if channels_pct[top_ch] >= 55.0:
                ch_zh = {"left": "左路", "center": "中路", "right": "右路"}[top_ch]
                positioning_feedback.append({
                    "title_zh": f"主要沿{ch_zh}活动（占比 {channels_pct[top_ch]:.0f}%）",
                    "title_en": f"Concentrated on the {top_ch} channel ({channels_pct[top_ch]:.0f}%)",
                    "tip_zh": f"你在{ch_zh}停留时间较多，可尝试根据球的位置适当内收接应或向弱侧转换创造空当。",
                    "tip_en": f"High occupancy in the {top_ch} lane — look for moments to tuck inside or switch play when marked tightly.",
                })
        if touches_count > 0:
            positioning_feedback.append({
                "title_zh": f"共捕捉到 {touches_count} 次触球回合、{sprints_count} 次冲刺",
                "title_en": f"{touches_count} touch sequences and {sprints_count} sprint bursts captured",
                "tip_zh": "建议逐条点看下方触球片段，对比无球冲刺后是否有效甩开防守球员获得传球路线。",
                "tip_en": "Step through each touch clip below and check how your sprint runs created passing lanes before receiving.",
            })
        elif sprints_count > 0:
            positioning_feedback.append({
                "title_zh": f"无球冲刺积极（{sprints_count} 次）",
                "title_en": f"Active off-the-ball runs ({sprints_count} sprints)",
                "tip_zh": "系统捕捉到多次高速跑动，可点开冲刺片段评估跑位时机是否与队友传球节奏同步。",
                "tip_en": "Check sprint clips to see if run timing aligned with teammates' passing windows.",
            })

        player_profile = {
            "team": player_team,
            "avg_position_m": avg_pos,
            "thirds_pct": thirds_pct,
            "channels_pct": channels_pct,
            "touches_count": touches_count,
            "sprints_count": sprints_count,
            "samples": len(player_pts),
            "positioning_feedback": positioning_feedback[:3],
        }

    return {
        "team_shape": team_shape or None,
        "attacking_zones": attacking_zones or None,
        "coach_clips": clips,
        "training_focus": training_focus[:3],
        "player_profile": player_profile,
        "left_defending_team": left_team,
        "right_defending_team": right_team,
    }
