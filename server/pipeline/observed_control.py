"""Separate individual contacts from bounded team continuity."""

from math import dist, isfinite


def _candidate(frame, players, ball):
    # Smoothing is useful for display, but can move a loose ball onto a foot.
    box = (
        ball.get("detector_bbox", ball.get("bbox"))
        if ball.get("source_frame") == frame
        else ball.get("bbox")
    )
    if (
        not box
        or len(box) != 4
        or ball.get("panorama_outside")
        or ball.get("on_pitch") is False
        or ball.get("active_play") is False
        or ball.get("scene_cut")
        or ball.get("continuity_break")
        or ball.get("ball_role")
        in ("spare", "not_ball", "not_match_ball", "unknown", "uncertain")
    ):
        return None
    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    near = []
    for pid, row in players.items():
        b = row.get("bbox")
        if not b or len(b) != 4 or b[3] <= b[1] or row.get("on_pitch") is False:
            continue
        h = b[3] - b[1]
        foot = ((b[0] + b[2]) / 2, b[3])
        delta = ((center[0] - foot[0]) / h, (center[1] - foot[1]) / h)
        ratio = dist(delta, (0, 0))
        if ratio <= 0.65:
            near.append((ratio, pid, delta))
    if not near:
        return None
    near.sort(key=lambda x: x[0])
    ratio, pid, delta = near[0]
    row = players[pid]
    # A second plausible foot (even with no kit assignment) makes ownership ambiguous.
    if (
        ratio > 0.55
        or row.get("team") not in (1, 2)
        or (len(near) > 1 and near[1][0] <= max(0.1, ratio * 1.5))
    ):
        return None
    # In an oblique view a loose ball nearer the camera can be close in
    # pixels to a player further upfield. Require vertical overlap with
    # the foot line, allowing a small box-localization error.
    if box[1] > row["bbox"][3] + 0.05 * (row["bbox"][3] - row["bbox"][1]):
        return None
    if not (ball.get("homography_stale") or row.get("homography_stale")):
        a, b = ball.get("position_transformed"), row.get("position_transformed")
        if a is not None and b is not None:
            separation = dist(a, b)
            if not isfinite(separation) or separation > 2.5:
                return None
    observed = (
        not any(r.get("interpolated") or r.get("is_estimated") for r in (ball, row))
        and ball.get("observation_source") == "detector"
        and ball.get("source_frame") == frame
        and row.get("observation_source") == "detector"
    )
    return pid, row["team"], delta, observed


def estimate_visible_control(tracks, fps, stride, ranges):
    """Require two observed anchors on one player. Never bridge a missed detector step."""
    players = tracks["players"]
    control = [0] * len(players)
    for group in players:
        for row in group.values():
            row.pop("has_ball", None)
            row.pop("possession_confidence", None)
            row.pop("control_source", None)
    for start, end in ranges:
        last = None
        for i in range(max(0, start), min(len(players), len(tracks["ball"]), end)):
            candidate = _candidate(i, players[i], tracks["ball"][i].get(1, {}))
            if candidate is None:
                last = None
                continue
            pid, team, delta, measured = candidate
            if last and (last[1:3] != (pid, team) or i - last[0] > stride):
                last = None
            if not measured:
                continue
            if last:
                gap = i - last[0]
                # Reject a ball merely passing across a player's feet.
                if dist(last[3], delta) <= 0.10 + 2.0 * gap / fps:
                    for j in range(last[0], i + 1):
                        control[j] = int(team)
                        row = players[j][pid]
                        row["has_ball"] = True
                        row["control_source"] = (
                            "observed" if j in (last[0], i) else "between_observations"
                        )
            last = (i, pid, team, delta)
    return control


def switches(teams):
    return sum(a in (1, 2) and b in (1, 2) and a != b for a, b in zip(teams, teams[1:]))


def _team_sample(frame, group, ball):
    """A team observation, a ball in transit, or a break in usable evidence."""
    if (
        ball.get("scene_cut")
        or ball.get("continuity_break")
        or ball.get("panorama_outside")
        or ball.get("on_pitch") is False
        or ball.get("active_play") is False
        or ball.get("ball_role")
        in ("spare", "not_ball", "not_match_ball", "unknown", "uncertain")
    ):
        return "break", None
    if (
        ball.get("observation_source") != "detector"
        or ball.get("source_frame") != frame
        or ball.get("interpolated")
        or ball.get("is_estimated")
    ):
        return "missing", None
    b = ball.get("detector_bbox", ball.get("bbox"))
    if (
        not b
        or len(b) != 4
        or not all(map(isfinite, b))
        or b[2] <= b[0]
        or b[3] <= b[1]
    ):
        return "break", None
    point = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    near = []
    for row in group.values():
        box = row.get("bbox")
        if not box or len(box) != 4 or row.get("on_pitch") is False:
            continue
        height = box[3] - box[1]
        if height <= 0:
            continue
        ratio = dist(point, ((box[0] + box[2]) / 2, box[3])) / height
        if ratio <= 0.70:
            near.append((ratio, row, height))
    if not near:
        return "transit", point
    teams = {r.get("team") for _, r, _ in near}
    if len(teams) != 1 or not teams.issubset({1, 2}):
        return "contested", point
    ratio, row, height = min(near, key=lambda r: r[0])
    if (
        ratio > 0.55
        or b[1] > row["bbox"][3] + 0.05 * height
        or row.get("interpolated")
        or row.get("is_estimated")
        or row.get("observation_source") != "detector"
    ):
        return "transit", point
    if not (ball.get("homography_stale") or row.get("homography_stale")):
        a, p = ball.get("position_transformed"), row.get("position_transformed")
        if a is not None and p is not None and not dist(a, p) <= 2.5:
            return "break", point
    return "contact", (point, int(row["team"]), height, ratio)


def estimate_team_control(tracks, fps, stride, ranges, *, carry_last_touch: bool = False, max_carry_seconds: float = 6.0):
    """Retrospective team continuity. Only personal observations can set has_ball.

    When carry_last_touch=True (production team-possession mode), carries the
    most recent confirmed team touch across live-play transit frames (up to
    max_carry_seconds) until the opposing team touches the ball or play breaks,
    matching standard Opta/broadcast team possession semantics (80-95% coverage,
    minimal unknown middle gaps).
    """
    ranges = list(ranges)
    visible = estimate_visible_control(tracks, fps, stride, ranges)
    result = visible.copy()
    players, balls = tracks["players"], tracks["ball"]
    sources = ["individual" if t else "outside" for t in visible]
    max_step = min(round(0.35 * fps), 3 * stride)
    contact_events = {}
    for start, end in ranges:
        last = None
        path = []
        last_observed_ball_f = None
        for i in range(max(0, start), min(end, len(players), len(balls))):
            event, sample = _team_sample(i, players[i], balls[i].get(1, {}))
            if event in ("transit", "contact", "contested"):
                last_observed_ball_f = i
            if not visible[i]:
                # Non-stride interpolated frames inside an active stride interval are not
                # dropped detections; mark them as transit while a ball track is active.
                if (
                    event == "missing"
                    and balls[i].get(1, {}).get("interpolated")
                    and last_observed_ball_f is not None
                    and (i - last_observed_ball_f < stride)
                ):
                    sources[i] = "transit"
                else:
                    sources[i] = event
            if last and (i - last[0] > 2.5 * fps or i - path[-1][0] > max_step):
                last, path = None, []
            if event in ("break", "contested") or (
                last and visible[i] not in (0, last[1])
            ):
                last, path = None, []
            if event == "transit" and last:
                path.append((i, sample))
            if event != "contact":
                continue
            point, team, height, ratio = sample
            contact_events[i] = (team, ratio)
            if last and team == last[1]:
                left, _, h, prior_ratio = last
                path.append((i, point))
                scale = min(height, h)
                length = sum(dist(a, b) for (_, a), (_, b) in zip(path, path[1:]))
                # Reject teleports and long detours between same-colour players.
                direct = dist(path[0][1], point)
                supported = (
                    visible[left] or visible[i] or min(ratio, prior_ratio) <= 0.30
                )
                if (
                    supported
                    and length <= 1.7 * direct + 0.65 * scale
                    and all(
                        dist(a, b) <= scale * (0.3 + 12 * (v - u) / fps)
                        for (u, a), (v, b) in zip(path, path[1:])
                    )
                ):
                    for j in range(left, i + 1):
                        if not visible[j]:
                            result[j] = team
                            sources[j] = "team_continuity"
            last, path = (i, team, height, ratio), [(i, point)]

    if carry_last_touch:
        max_carry_frames = max(int(round(max_carry_seconds * fps)), stride * 2)
        for start, end in ranges:
            lo = max(0, start)
            hi = min(end, len(players), len(balls))
            active_team = 0
            last_touch_f = None
            first_touch_f = None
            first_touch_team = 0
            for i in range(lo, hi):
                b = balls[i].get(1, {})
                if (
                    b.get("scene_cut")
                    or b.get("panorama_outside")
                    or b.get("on_pitch") is False
                    or b.get("active_play") is False
                ):
                    active_team = 0
                    last_touch_f = None
                    continue
                if result[i] in (1, 2):
                    active_team = result[i]
                    last_touch_f = i
                    if first_touch_f is None:
                        first_touch_f, first_touch_team = i, active_team
                elif i in contact_events and contact_events[i][1] <= 0.50:
                    active_team = contact_events[i][0]
                    last_touch_f = i
                    result[i] = active_team
                    sources[i] = "last_touch_carry"
                    if first_touch_f is None:
                        first_touch_f, first_touch_team = i, active_team
                elif active_team in (1, 2) and last_touch_f is not None:
                    if (i - last_touch_f) <= max_carry_frames:
                        result[i] = active_team
                        sources[i] = "last_touch_carry"
                    else:
                        active_team = 0
                        last_touch_f = None
            # Gently backfill short opening run before the first confirmed touch (<=2.5s)
            if first_touch_f is not None and (first_touch_f - lo) <= int(round(2.5 * fps)):
                for i in range(lo, first_touch_f):
                    if result[i] == 0 and sources[i] != "break":
                        result[i] = first_touch_team
                        sources[i] = "last_touch_carry"

    tracks["team_control_source"] = sources
    return result
