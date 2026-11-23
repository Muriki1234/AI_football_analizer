"""Merge approximate playback points into the normal minimap artifact."""

import math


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
