"""Unit tests for manual panorama FIFA calibration -> 2D pitch coords, target kinematics & ball."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from server.pipeline.field_panorama import (
    FieldPanorama,
    PREVIEW_HEIGHT,
    PREVIEW_WIDTH,
    add_panorama_samples,
    apply_prepared_panorama_calibration,
    compose_panorama_homography_cm,
)
from server.pipeline.samurai_kinematics import project_target_positions, target_motion_summary


def _make_synthetic_video(path: Path, n_frames: int = 30, w: int = 1920, h: int = 1080):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))
    base = np.zeros((h, w, 3), dtype=np.uint8)
    base[:, :] = (34, 139, 34)
    for _ in range(n_frames):
        writer.write(base)
    writer.release()


class TestPanoramaCalibrationPipeline(unittest.TestCase):
    def test_compose_panorama_homography_maps_to_exact_fifa_meters(self):
        # Preview plane: x in [120, 840] -> FIFA x in [0, 105]; y in [180, 420] -> FIFA y in [0, 68]
        # Normalized preview: u_norm = u_ref / 960, v_norm = v_ref / 960
        # u_field = (u_norm * 960 - 120) / 720 = (960 / 720) * u_norm - 120 / 720
        # v_field = (v_norm * 960 - 180) / 240 = (960 / 240) * v_norm - 180 / 240
        m_inv = [
            960.0 / 720.0, 0.0, -120.0 / 720.0,
            0.0, 960.0 / 240.0, -180.0 / 240.0,
            0.0, 0.0, 1.0,
        ]
        m_reg = np.eye(3, dtype=np.float64)
        h_cm = compose_panorama_homography_cm(m_reg, m_inv, frame_w=1920, frame_h=1080)
        self.assertIsNotNone(h_cm)

        # Center of 1920x1080 frame -> preview (480, 270) -> u_field = 0.5, v_field = 90/240 = 0.375
        # FIFA center: (52.5 m, 25.5 m)
        bboxes = {0: [960.0 - 20.0, 540.0 - 80.0, 40.0, 80.0]}  # footpoint = (960, 540)
        pts = project_target_positions(bboxes, [h_cm])
        self.assertIn(0, pts)
        self.assertAlmostEqual(pts[0][0], 52.5, places=3)
        self.assertAlmostEqual(pts[0][1], 25.5, places=3)

    def test_apply_prepared_panorama_calibration_populates_tracks_and_running_stats(self):
        m_inv = [
            960.0 / 720.0, 0.0, -120.0 / 720.0,
            0.0, 960.0 / 240.0, -180.0 / 240.0,
            0.0, 0.0, 1.0,
        ]
        n_frames = 60
        fps = 30.0
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "test.mp4"
            _make_synthetic_video(vid_path, n_frames=n_frames, w=1920, h=1080)

            # Player runs horizontally across 2 seconds (60 frames):
            # preview x from 300 -> 480 => u_field 0.25 -> 0.50 => 26.25 m?
            # Wait: 0.25 * 105 = 26.25m to 0.50 * 105 = 52.5m => 26.25m in 2s = 13.1 m/s (too fast!).
            # Use 12 m in 2s = 6.0 m/s (21.6 km/h, realistic fast run):
            # delta_u_field = 12.0 / 105.0 => delta_x_prev = 12.0 / 105.0 * 720 = 82.2857 px
            # full-res x = preview_x * 2
            players = []
            ball = []
            tracked_bboxes = {}
            for i in range(n_frames):
                t = i / float(n_frames - 1)
                x_prev = 360.0 + t * (12.0 / 105.0 * 720.0)
                y_prev = 300.0
                fx = x_prev * (1920.0 / PREVIEW_WIDTH)
                fy = y_prev * (1080.0 / PREVIEW_HEIGHT)
                players.append({
                    1: {"bbox": [fx - 15.0, fy - 70.0, fx + 15.0, fy], "position": [fx, fy], "team": 1}
                })
                ball.append({
                    1: {"bbox": [fx + 20.0, fy - 12.0, fx + 32.0, fy], "position": [fx + 26.0, fy - 6.0]}
                })
                tracked_bboxes[i] = [fx - 15.0, fy - 70.0, 30.0, 70.0]

            tracks = {"players": players, "ball": ball, "referees": [{} for _ in range(n_frames)]}
            fake_pano = FieldPanorama(None, {}, {}, {0: np.eye(3)})
            prepared = {"reference": {"total": n_frames, "transforms": {}}, "fit": {"forward": [1, 0, 0, 0, 1, 0, 0, 0, 1], "inverse": m_inv}}

            with patch("server.pipeline.field_panorama._prepared_reference", return_value=(fake_pano, prepared["fit"])), \
                 patch.object(FieldPanorama, "register", return_value=np.eye(3, dtype=np.float64)):
                res = apply_prepared_panorama_calibration(str(vid_path), tracks, prepared, stride=3)

                self.assertTrue(res["applied"])
                self.assertEqual(res["covered_frames"], n_frames)
                self.assertAlmostEqual(res["coverage"], 1.0, places=3)

                # Verify canonical tracks fields populated
                self.assertIn("position_transformed", tracks["players"][0][1])
                self.assertIn("position_minimap", tracks["players"][0][1])
                self.assertIn("position_transformed", tracks["ball"][0][1])

                # Verify SAMURAI target kinematics produces real distance (~12m) & speed (~21.6 km/h)
                pts = project_target_positions(tracked_bboxes, res["frame_homographies"])
                self.assertEqual(len(pts), n_frames)
                summary = target_motion_summary(tracked_bboxes, pts, [(0, n_frames - 1)], fps=fps)
                self.assertEqual(summary["speed_reliability"], "ok")
                self.assertEqual(summary["pitch_coordinate_coverage_pct"], 100.0)
                self.assertAlmostEqual(summary["total_distance_m"], 12.0, delta=0.8)
                self.assertGreater(summary["avg_speed_kmh"], 18.0)
                self.assertLess(summary["avg_speed_kmh"], 25.0)

                # Verify add_panorama_samples also projects ball coordinates
                payload = {"sample_indices": [0, 15, 30, 45]}
                add_panorama_samples(payload, str(vid_path), players, tracked_bboxes, prepared=prepared, ball=ball)
                self.assertIn("panorama", payload)
                self.assertIn("ball", payload["panorama"])
                self.assertEqual(len(payload["panorama"]["ball"]), 4)
                self.assertIsNotNone(payload["panorama"]["ball"][0])


if __name__ == "__main__":
    unittest.main()
