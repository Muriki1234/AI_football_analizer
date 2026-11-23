"""Local approximate minimap and running estimates for grass roots video."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
import json

import cv2
import numpy as np

from .grassroots_camera_motion import background_affine
from .grassroots_preview_field import (
    FIELD_HALF_LENGTH,
    FIELD_HALF_WIDTH,
    RING,
    estimate_boundary_geometry,
    estimate_circle_geometry,
    projective_camera_motion,
)

CIRCLE_RADIUS_METRES = 9.15
CENTRE_SUPPORT_RADIUS = 1.25
MINIMUM_ESTIMATE_SECONDS = 1.5
ASSUMED_FIELD = (2 * FIELD_HALF_LENGTH * CIRCLE_RADIUS_METRES,
                 2 * FIELD_HALF_WIDTH * CIRCLE_RADIUS_METRES)


def project(matrix, points):
    values = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(values, matrix)[:, 0]


@dataclass(frozen=True)
class FieldPose:
    matrix: np.ndarray
    method: str

    def move(self, motion):
        return FieldPose(motion @ self.matrix, self.method)

    def includes(self, xy):
        if self.method == "midfield_markings":
            return np.linalg.norm(xy) <= CENTRE_SUPPORT_RADIUS
        return abs(xy[0]) <= FIELD_HALF_LENGTH and abs(xy[1]) <= FIELD_HALF_WIDTH


class Players:
    """Short sampled tracks with camera-compensated assignment."""

    def __init__(self):
        self.active = []
        self.next_id = 1

    def associate(self, boxes, motion):
        active = self.active if motion is not None else []
        prior = np.array([self.foot(box) for _, box in active]).reshape(-1, 2)
        current = np.array([self.foot(box) for box in boxes]).reshape(-1, 2)
        assigned = {}
        if len(prior) and len(current):
            from scipy.optimize import linear_sum_assignment

            predicted = project(motion, prior)
            distances = np.linalg.norm(predicted[:, None] - current[None, :], axis=2)
            old_height = np.array([box[3] - box[1] for _, box in active])
            new_height = boxes[:, 3] - boxes[:, 1]
            fractions = new_height[None, :] / np.maximum(1, old_height[:, None])
            allowed = (distances <= np.maximum(8, 0.49 * old_height[:, None]))
            allowed &= (fractions >= 0.57) & (fractions <= 1.65)
            rows, cols = linear_sum_assignment(np.where(allowed, distances, 1e5))
            assigned = {col: active[row][0] for row, col in zip(rows, cols) if allowed[row, col]}
        self.active = []
        for index, box in enumerate(boxes):
            track_id = assigned.get(index)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
            self.active.append((track_id, box))
        return self.active

    @staticmethod
    def foot(box):
        return [(box[0] + box[2]) / 2, box[3]]


def field_pose(image, field_model, contrast):
    boundary, _ = estimate_boundary_geometry(image)
    if boundary is not None and boundary["paint_score"] >= 0.68:
        return FieldPose(np.asarray(boundary["pitch_to_image"]), "touchlines_and_midline")
    lookup = {}
    cutoff = image.shape[0] // 3
    for label, view, offset in (
        ("original", image, 0),
        ("contrast", contrast, 0),
        ("crop", contrast[cutoff:], cutoff),
    ):
        result = field_model.predict(view, imgsz=640, conf=0.1, device="cpu", verbose=False)[0].keypoints
        if result is None or not len(result.xy):
            continue
        lookup[label] = {
            str(index): [float(x), float(y + offset)]
            for index, ((x, y), confidence) in enumerate(
                zip(result.xy[0].cpu().numpy(), result.conf[0].cpu().numpy())
            )
            if index in (13, 14, 27, 28) and confidence > 0.55 and x > 0 and y > 0
        }
    selected = estimate_circle_geometry(lookup, cv2.cvtColor(contrast, cv2.COLOR_BGR2LAB)[:, :, 0])
    if selected is None:
        return None
    _, matrix, _ = selected
    return FieldPose(matrix, "midfield_markings")


def compatible_pose(candidate, transported):
    if candidate.method != transported.method:
        return False
    references = RING[::32]
    delta = project(candidate.matrix, references) - project(transported.matrix, references)
    return bool(np.percentile(np.linalg.norm(delta, axis=1), 90) <= 9)


def ring_visible(pose, image_shape):
    image = project(pose.matrix, RING[::16])
    inside = (image[:, 0] >= 0) & (image[:, 0] < image_shape[1])
    inside &= (image[:, 1] >= 0) & (image[:, 1] < image_shape[0])
    return bool(inside.mean() >= 0.70)


def supports_ring(pose, luminance):
    contour = project(pose.matrix, RING[::4])
    axis = np.gradient(contour, axis=0)
    normal = np.column_stack((-axis[:, 1], axis[:, 0]))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    h, w = luminance.shape
    def sample(offset):
        x, y = np.rint(contour + offset * normal).astype(int).T
        return luminance[y.clip(0, h - 1), x.clip(0, w - 1)].astype(float)
    contrast = np.maximum.reduce([sample(i) for i in (-3, -1, 0, 1, 3)])
    contrast -= np.maximum(sample(-7), sample(7))
    visible = ((contour[:, 0] >= 7) & (contour[:, 0] < w - 7) &
               (contour[:, 1] >= 7) & (contour[:, 1] < h - 7))
    found = visible & (contrast >= 5)
    return sum(part.mean() >= 0.18 for part in np.array_split(found, 6)) >= 4


def nearby_grass(image, pixel):
    x, y = np.rint(pixel).astype(int)
    patch = image[max(0, y - 2): y + 4, max(0, x - 5): x + 6].astype(np.int16)
    if not patch.size:
        return False
    blue, green, red = np.moveaxis(patch, -1, 0)
    return bool(np.mean((green - red >= 1) & (green - blue >= 15)) >= 0.15)


def estimate_running(observations, sample_seconds):
    """Time and distance only from contiguous samples in the same field pose segment."""
    cadence = max(1, round(0.5 / sample_seconds))
    radius = max(1, round(0.16 / sample_seconds))
    windows = []
    for _, group in groupby(
        enumerate(observations), key=lambda pair: (pair[1][0] - pair[0], pair[1][2]),
    ):
        chunk = [point for _, point in group]
        endpoints = list(range(0, len(chunk), cadence))
        tail = (len(chunk) - 1 - endpoints[-1]) * sample_seconds
        if tail >= 0.3:
            endpoints.append(len(chunk) - 1)
        samples = {
            i: np.median([point[1] for point in chunk[max(0, i - radius): i + radius + 1]], axis=0)
            for i in endpoints
        }
        for start, end in zip(endpoints, endpoints[1:]):
            time = (end - start) * sample_seconds
            distance = float(np.linalg.norm(samples[end] - samples[start])) * CIRCLE_RADIUS_METRES
            if distance / time * 3.6 <= 42:
                windows.append((chunk[start][0], chunk[end][0], time, distance if distance >= 0.22 else 0.0))
    intervals = []
    batch = []
    for window in windows:
        if batch and window[0] != batch[-1][1]:
            if sum(row[2] for row in batch) >= MINIMUM_ESTIMATE_SECONDS:
                intervals.extend(batch)
            batch = []
        batch.append(window)
    if sum(row[2] for row in batch) >= MINIMUM_ESTIMATE_SECONDS:
        intervals.extend(batch)
    seconds = sum(row[2] for row in intervals)
    if seconds < MINIMUM_ESTIMATE_SECONDS:
        return None
    metres = sum(row[3] for row in intervals)
    return {
        "distance_m": round(metres, 1),
        "average_speed_kmh": round(metres / seconds * 3.6, 1),
        "included_seconds": round(seconds, 1),
        "intervals": [[lo, hi] for lo, hi, _, _ in intervals],
    }


def fill_minimap_gaps(samples, field_projections, player_feet, camera_steps):
    """Use the first/last usable projection for display only."""
    first = next((index for index, matrix in enumerate(field_projections) if matrix is not None), None)
    if first is None:
        return
    limits = np.array([FIELD_HALF_LENGTH, FIELD_HALF_WIDTH])

    def show(index, inverse):
        sample, feet = samples[index], player_feet[index]
        if sample["dots"] or not feet:
            return
        positions = project(inverse, [pixel for _, pixel in feet])
        sample["dots"] = [
            [track_id, *np.round(np.clip(position, -limits, limits), 4).tolist()]
            for (track_id, _), position in zip(feet, positions)
            if np.isfinite(position).all()
        ]
        if sample["dots"]:
            sample["method"] = "reference_projection"

    inverse = field_projections[first]
    for index in range(first - 1, -1, -1):
        step = camera_steps[index + 1]
        if step is not None:
            inverse = inverse @ step
        show(index, inverse)

    inverse = field_projections[first]
    for index in range(first + 1, len(samples)):
        if field_projections[index] is not None:
            inverse = field_projections[index]
        elif camera_steps[index] is not None:
            inverse = inverse @ np.linalg.inv(camera_steps[index])
        show(index, inverse)


def analyze(video_path, progress=None, *, tracked_players=None, keypoint_model_path=None):
    """Estimate positions and running on visible segments in source frame order."""
    from ultralytics import YOLO
    import torch

    root = Path(__file__).resolve().parents[2]
    detector = None
    classes = []
    if tracked_players is None:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        cv2.setNumThreads(2)
        detector = YOLO(str(root / "backend/weights/football/best.pt"))
        classes = [i for i, name in detector.names.items() if "player" in name.lower() or "person" in name.lower()]
        if not classes:
            raise ValueError("The player model has no player class.")
    field_model = YOLO(str(keypoint_model_path or root / "backend/weights/keypoints/best.pt"))
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or not total:
        cap.release()
        raise ValueError("Could not read the uploaded video.")
    stride = max(1, round(fps / 10))
    period = stride / fps
    keyframe_step = max(1, round(1 / period))
    stage = Players()
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
    before = pose = None
    segment = seeded = 0
    observations = defaultdict(list)
    samples = []
    field_projections = []
    player_feet = []
    camera_steps = []
    try:
        for frame in range(total):
            if not cap.grab():
                break
            if frame % stride:
                continue
            ok, im = cap.retrieve()
            if not ok:
                break
            index = frame // stride
            scale = 960 / im.shape[1]
            if scale != 1:
                interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
                im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=interpolation)
            motion = None
            if before is not None:
                change = background_affine(before, im)
                if change["valid"] and change["p95_error_px"] <= 2.8:
                    motion = np.vstack((change["matrix"], [0., 0., 1.]))
                elif pose is not None:
                    motion = projective_camera_motion(before, im)
            pose = pose.move(motion) if pose is not None and motion is not None else None
            if pose and (index - seeded) * period > 2.4:
                pose = None
            if index % keyframe_step == 0:
                lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                proposed = field_pose(im, field_model, cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
                if proposed is not None:
                    if pose is not None and compatible_pose(proposed, pose):
                        seeded = index
                    elif pose is None or pose.method != "midfield_markings" or not supports_ring(pose, lab[:, :, 0]):
                        segment += 1
                        pose = proposed
                        seeded = index
                if progress:
                    progress(min(0.98, frame / total))
            if pose is not None and pose.method == "midfield_markings" and not ring_visible(pose, im.shape):
                pose = None
            if tracked_players is None:
                crop = round(im.shape[0] * 0.35)
                detected = detector.predict(im[crop:], imgsz=960, conf=0.15, iou=0.45,
                                            classes=classes, device="cpu", verbose=False)[0]
                boxes = detected.boxes.xyxy.cpu().numpy()
                boxes[:, [1, 3]] += crop
                tracks = stage.associate(boxes, motion)
            else:
                frame_players = tracked_players[frame] if frame < len(tracked_players) else {}
                tracks = []
                for tid, info in frame_players.items():
                    box = np.asarray(info.get("bbox"), dtype=float)
                    if box.shape == (4,) and np.isfinite(box).all():
                        tracks.append((int(tid), box * scale))
            dots = []
            feet = [(tid, stage.foot(box)) for tid, box in tracks]
            grass_feet = [
                (tid, pixel) for tid, pixel in feet
                if pixel[1] < im.shape[0] - 2 and nearby_grass(im, pixel)
            ]
            player_feet.append(grass_feet or feet)
            inverse = None
            if pose is not None:
                inverse = np.linalg.inv(pose.matrix)
                for tid, pixel in grass_feet:
                    position = project(inverse, [pixel])[0]
                    if not np.isfinite(position).all() or not pose.includes(position):
                        continue
                    observations[tid].append((index, position, segment))
                    dots.append([tid, round(float(position[0]), 4), round(float(position[1]), 4)])
            samples.append({"time": round(frame / fps, 4), "detections": len(tracks), "dots": dots,
                            "method": pose.method if pose else None, "segment": segment if pose else None})
            field_projections.append(inverse if dots else None)
            camera_steps.append(motion)
            before = im
    finally:
        cap.release()
    if not samples:
        raise ValueError("No video frames could be decoded.")
    players = {
        track: stats for track, history in observations.items()
        if (stats := estimate_running(history, period)) is not None
    }
    supported = sum(bool(sample["dots"]) for sample in samples) * period
    fill_minimap_gaps(samples, field_projections, player_feet, camera_steps)
    coverage = sum(bool(sample["dots"]) for sample in samples) * period
    return {
        "mode": "approximate",
        "source_fps": fps,
        "sample_seconds": period,
        "min_estimate_seconds": MINIMUM_ESTIMATE_SECONDS,
        "duration_seconds": round(len(samples) * period, 1),
        "coverage_seconds": round(coverage, 1),
        "supported_minimap_seconds": round(supported, 1),
        "field_half_size": [FIELD_HALF_LENGTH, FIELD_HALF_WIDTH],
        "assumed_field_size_m": [round(m, 1) for m in ASSUMED_FIELD],
        "assumed_circle_radius_m": CIRCLE_RADIUS_METRES,
        "midfield_support_radius": CENTRE_SUPPORT_RADIUS,
        "players": players,
        "samples": samples,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    report = analyze(args.video, lambda ratio: print(f"{ratio:.3f}", flush=True))
    args.result.write_text(json.dumps(report, separators=(",", ":")), encoding="utf-8")
