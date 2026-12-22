"""Detect repeated high-visibility vest and flag observations for role screening."""

from bisect import bisect_left

import cv2
import numpy as np


def flag_signal(im, box):
    """A vest alone never establishes a role. Return only a paired flag signal."""
    l, t, r, b = box
    if (
        not np.isfinite(box).all()
        or l < 0
        or t < 0
        or r <= l
        or r > im.shape[1]
        or b > im.shape[0]
    ):
        return None
    h = b - t
    if h < 40:
        return None
    vest = im[
        int(t + 0.21 * h) : int(t + 0.49 * h),
        int(l + 0.2 * (r - l)) : int(r - 0.2 * (r - l)),
    ]
    if not vest.size:
        return None
    vh, vs, vv = cv2.split(cv2.cvtColor(vest, cv2.COLOR_BGR2HSV))
    if ((vh > 31) & (vh < 56) & (vs > 115) & (vv > 85)).mean() < 0.22:
        return None
    x = (l + r) / 2
    for label, upper, lower, radius in (
        ("low", 0.50, 0.95, 0.53),
        ("raised", -0.18, 0.41, 0.95),
    ):
        crop = im[
            max(0, int(t + h * upper)) : int(t + h * lower),
            max(0, int(x - h * radius)) : int(x + h * radius),
        ]
        if crop.size == 0:
            continue
        if label == "raised":
            # Ignore the torso, shorts and central head region.
            center = int(x) - max(0, int(x - h * radius))
            crop = crop.copy()
            crop[:, max(0, center - round(0.29 * h)) : center + round(0.29 * h)] = 0
        if _flag_colors(crop, h):
            return label
    return None


def flag_evidence(im, box):
    return flag_signal(im, box) == "low"


def _flag_colors(crop, h):
    hue, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    orange = ((hue <= 16) | (hue >= 175)) & (s >= 135) & (v >= 85)
    yellow = (hue >= 20) & (hue <= 44) & (s >= 110) & (v >= 90)
    radius = max(1, int(0.09 * h))
    edge = cv2.dilate(yellow.astype("uint8"), np.ones((radius * 2 + 1,) * 2, np.uint8))
    both = orange & (edge > 0)
    return bool(
        both.sum() > 0.002 * h * h
        and orange.sum() > 0.003 * h * h
        and yellow.sum() > 0.003 * h * h
    )


def official_intervals(observations, fps, stride):
    """Restrict uncertainty to the time span of repeated positive evidence."""
    result = []
    for pid, seq in observations.items():
        votes = sorted({i for i, v in seq if v})
        minimum = max(4, round(1.2 * fps / stride))
        for k, i in enumerate(votes):
            window = votes[k : bisect_left(votes, i + 2 * fps, lo=k)]
            if len(window) < minimum or window[-1] - i < fps:
                continue
            if result and result[-1][0] == int(pid) and i <= result[-1][2]:
                result[-1] = (int(pid), result[-1][1], window[-1])
            else:
                result.append((int(pid), i, window[-1]))
    return result


def withhold_official_control(players, intervals):
    """Keep the box as a competitor so control cannot shift to a more distant player."""
    for pid, a, b in intervals:
        for i in range(a, b + 1):
            if pid in players[i]:
                players[i][pid]["team"] = 0
                players[i][pid]["possible_official"] = True


def collect_flag_signals(rows, image, *, segment_start=0):
    """Attach evidence to measured boxes so it follows kit splits and ID repair."""
    for pid, row in rows.items():
        if (
            row.get("observation_source") != "detector"
            or row.get("interpolated")
            or row.get("is_estimated")
            or row.get("bbox") is None
            or len(row["bbox"]) != 4
        ):
            continue
        signal = flag_signal(image, row["bbox"])
        if signal:
            row["_flag_vote"] = ((segment_start, int(pid)), signal)


def screen_assistant_officials(players, fps, stride):
    """Abstain on supported intervals only. Never infer a whistle or change the clock."""
    if not np.isfinite(fps) or fps <= 0 or stride < 1:
        raise ValueError("Invalid flag sampling rate")
    runs = []
    active = {}
    for i, group in enumerate(players):
        for pid, row in group.items():
            vote = row.pop("_flag_vote", None)
            if row.get("scene_cut") or row.get("continuity_break"):
                active.pop(pid, None)
                continue
            if (
                not vote
                or row.get("observation_source") != "detector"
                or row.get("interpolated")
                or row.get("is_estimated")
            ):
                continue
            original, label = vote
            previous = active.get(pid)
            if (
                previous is None
                or original != previous[0]
                or i - previous[1][-1][0] > max(2 * stride, round(0.4 * fps))
                or any(pid not in players[j] for j in range(previous[1][-1][0] + 1, i))
            ):
                seq = []
                runs.append((int(pid), seq))
                active[pid] = (original, seq)
            active[pid][1].append((i, label))
    intervals = []
    raised = []
    for pid, seq in runs:
        low = [(i, label == "low") for i, label in seq]
        for _, start, end in official_intervals({pid: low}, fps, stride):
            # A raised-only run can be a spectator against a bright background.
            # Require a sustained transition immediately after the low flag.
            extension = []
            for i, label in seq:
                if i <= end:
                    continue
                if (
                    label != "raised"
                    or i - (extension[-1] if extension else end) > 2 * stride
                ):
                    break
                extension.append(i)
            if len(extension) >= max(3, round(0.3 * fps / stride)):
                end = extension[-1]
                raised.append((pid, extension[0], end))
            intervals.append((pid, start, end))
    withhold_official_control(players, intervals)
    for pid, start, end in intervals:
        for i in range(start, end + 1):
            row = players[i][pid]
            if "team_color" in row:
                row["team_color"] = np.array([128, 128, 128])
    return {"intervals": intervals, "raised": raised}


def excluded_controllers(tracks):
    """Pass detection uses global team IDs, so apply a separate frame-local veto."""
    result = {}
    for pid, start, end in tracks.get("assistant_official_review", {}).get(
        "intervals", ()
    ):
        for i in range(start, end + 1):
            result.setdefault(i, set()).add(pid)
    return result
