"""Merge approximate playback points into the normal minimap artifact."""

import math
from statistics import quantiles


def add_tracking_minimap(payload, tracked_players, tracked_bboxes=None):
    """Show image-relative movement when there is no calibrated pitch position."""
    def finite_box(box):
        try:
            return len(box) == 4 and all(map(math.isfinite, box))
        except TypeError:
            return False

    footprints = []
    axes = ([], [])
    tracked_bboxes = tracked_bboxes or {}

    def read_feet(frame):
        dots = []
        players = tracked_players[frame] if frame < len(tracked_players) else {}
        for track, info in (players or {}).items():
            box = info.get("bbox")
            if not finite_box(box):
                continue
            left, top, right, bottom = box
            if left >= right or top >= bottom:
                continue
            x, y = (left + right) / 2, bottom
            dots.append((int(track), x, y, int(info.get("team") or 0)))
        # Keep the selected player highlighted within the relative map.
        selected = tracked_bboxes.get(frame)
        if finite_box(selected):
            left, top, width, height = selected
            if width > 0 and height > 0:
                x, y = left + width / 2, top + height
                dots.append((-1, x, y, 0))
        return dots

    for frame in payload["sample_indices"]:
        source = frame
        feet = read_feet(frame)
        if not feet and frame > 0:
            # Use the immediately preceding observed frame for a dropped
            # sample. Keep its original timestamp for movement calculations.
            source = frame - 1
            feet = read_feet(source)
        footprints.append((source, feet))
        for _, x, y, _ in feet:
            axes[0].append(x)
            axes[1].append(y)

    if not axes[0]:
        return

    def bounds(values):
        if len(values) < 20:
            return min(values), max(values)
        thresholds = quantiles(values, n=20, method="inclusive")
        return thresholds[0], thresholds[-1]

    x_min, x_max = bounds(axes[0])
    y_min, y_max = bounds(axes[1])
    pitch = payload["pitch"]
    flags = [False] * len(footprints)
    previous, movement = {}, {}

    def fraction(value, start, stop):
        return (value - start) / (stop - start) if stop - start >= 1 else 0.5

    for index, (frame, feet) in enumerate(footprints):
        if not feet or payload["frames"][index]:
            continue
        dots = []
        for track, foot_x, foot_y, team in feet:
            depth = min(1, max(0, fraction(foot_y, y_min, y_max)))
            across = fraction(foot_x, x_min, x_max) - 0.5
            # A shallow widening toward the far end improves readability of
            # the display grid. It does not establish pitch geometry.
            x = min(0.96, max(0.04, 0.5 + 0.8 * across / (0.8 + 0.2 * depth)))
            y = 0.06 + 0.88 * depth ** 1.35
            dot = {"id": track, "x": round(x * pitch["length"], 1),
                   "y": round(y * pitch["width"], 1), "t": team}
            if track == -1:
                dot["tr"] = 1
            dots.append(dot)

            if track in previous:
                last_frame, last_x, last_y = previous[track]
                if 0 < frame - last_frame <= payload["sample_stride"]:
                    distance, seconds = movement.get(track, (0.0, 0.0))
                    step = math.hypot(x - last_x, y - last_y) * (100 / math.sqrt(2))
                    movement[track] = (distance + step, seconds + (frame - last_frame) / payload["fps"])
            previous[track] = (frame, x, y)
        payload["frames"][index] = dots
        flags[index] = True

    if any(flags):
        payload["approximate_samples"] = flags
        payload["tracking_only"] = True
        payload["tracking_only_movement"] = {
            track: {"grid_travel_pct": round(distance, 1), "included_seconds": round(seconds, 1)}
            for track, (distance, seconds) in movement.items()
        }


def add_approximate_minimap(payload, preview, tracked_players):
    samples = preview.get("samples", [])
    period = preview.get("sample_seconds", 0)
    if not samples or period <= 0:
        return
    fps = payload["fps"]
    if not math.isclose(preview["source_fps"], fps, abs_tol=0.002):
        return
    pitch = payload["pitch"]
    half_x, half_y = preview["field_half_size"]
    flags = [False] * len(payload["frames"])
    for index, frame_number in enumerate(payload["sample_indices"]):
        native = payload["frames"][index]
        if any(dot["id"] != -1 for dot in native):
            continue
        offset = frame_number / fps
        source_index = min(round(offset / period), len(samples) - 1)
        sample = samples[source_index]
        if abs(sample["time"] - offset) > period:
            continue
        tracks = tracked_players[frame_number] if frame_number < len(tracked_players) else {}
        dots = [
            {
                "id": track,
                "x": round((x / half_x + 1) * pitch["length"] / 2, 1),
                "y": round((y / half_y + 1) * pitch["width"] / 2, 1),
                "t": int(tracks.get(track, tracks.get(str(track), {})).get("team") or 0),
            }
            for track, x, y in sample["dots"]
        ]
        if dots:
            flags[index] = True
            payload["frames"][index] = [*native, *dots]
    if any(flags):
        payload["approximate_samples"] = flags
        payload["approximate_running"] = preview["players"]
