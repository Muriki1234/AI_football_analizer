"""Unit tests for single_view_metrology.py (pinhole height metrology & camera pan compensation)."""

import unittest
import numpy as np

from server.pipeline.single_view_metrology import (
    DEFAULT_PLAYER_HEIGHT_M,
    apply_single_view_metrology_fallback,
    calibrate_single_view_metrology,
)


class TestSingleViewMetrology(unittest.TestCase):
    def _build_synthetic_scene(self, n_frames: int = 80, cam_pan_x_per_frame: float = 0.0):
        """
        True pinhole camera: C_z = 5.0m, H_p = 1.78m => slope a = H_p / C_z = 0.356.
        y_horizon = 200.0 px.
        At foot_y = 500.0 px: h(500) = 0.356 * 300 = 106.8 px => mpp_x = 1.78 / 106.8 = 0.016667 m/px (60 px/m).
        Player 1: stationary on pitch (only drifts in image by cam_pan_x_per_frame).
        Player 2: running right at 5.0 m/s = 18.0 km/h => 300 px/s = 12.0 px/frame at 25fps (+ cam_pan_x).
        """
        a = DEFAULT_PLAYER_HEIGHT_M / 5.0  # 0.356
        y_hor = 200.0
        players = []
        # Background players at varying depths to supply clean perspective gradient
        depth_ys = [300.0, 360.0, 420.0, 480.0, 540.0, 620.0, 700.0, 780.0]
        for fi in range(n_frames):
            row = {}
            pan_shift = cam_pan_x_per_frame * fi
            for idx, fy in enumerate(depth_ys):
                bh = a * (fy - y_hor)
                bw = bh * 0.38
                cx = 200.0 + idx * 140.0 + pan_shift
                row[10 + idx] = {"bbox": [cx - bw / 2, fy - bh, cx + bw / 2, fy]}

            # Player 1: stationary at fy=500
            fy1 = 500.0
            bh1 = a * (fy1 - y_hor)
            cx1 = 600.0 + pan_shift
            row[1] = {"bbox": [cx1 - bh1 * 0.2, fy1 - bh1, cx1 + bh1 * 0.2, fy1]}

            # Player 2: running laterally at 5.0 m/s = 18.0 km/h at fy=500 (12 px/frame at 25fps)
            fy2 = 500.0
            bh2 = a * (fy2 - y_hor)
            cx2 = 400.0 + fi * 12.0 + pan_shift
            row[2] = {"bbox": [cx2 - bh2 * 0.2, fy2 - bh2, cx2 + bh2 * 0.2, fy2]}
            players.append(row)

        cam_steps = {}
        if cam_pan_x_per_frame != 0.0:
            for fi in range(3, n_frames, 3):
                cam_steps[fi] = np.array([[1.0, 0.0, cam_pan_x_per_frame * 3.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        return {"players": players}, cam_steps

    def test_recovers_exact_camera_elevation_and_lateral_scale(self):
        tracks, _ = self._build_synthetic_scene(n_frames=40)
        calib = calibrate_single_view_metrology(tracks, frame_w=1920, frame_h=1080)
        self.assertIsNotNone(calib)
        self.assertAlmostEqual(calib.camera_height_m, 5.0, delta=0.15)
        self.assertAlmostEqual(calib.height_model.y_horizon, 200.0, delta=3.0)
        self.assertAlmostEqual(calib.mpp_x(500.0), 1.0 / 60.0, delta=0.001)

    def test_camera_pan_compensation_isolates_true_running_speed(self):
        # Heavy camera pan: +8 px/frame (would look like ~12 km/h fake speed without compensation!)
        tracks, cam_steps = self._build_synthetic_scene(n_frames=80, cam_pan_x_per_frame=8.0)
        res = apply_single_view_metrology_fallback(
            tracks, fps=25.0, frame_w=1920, frame_h=1080, camera_steps=cam_steps, cam_stride=3,
        )
        self.assertTrue(res["applied"])
        self.assertEqual(res["speed_calibration_engine"], "single_view_perspective_metrology")

        # Stationary Player 1 must read ~0 km/h and ~0m distance despite +8 px/frame camera pan
        p1_speeds = [tracks["players"][f][1]["speed"] for f in range(10, 75)]
        p1_dist = tracks["players"][-1][1]["distance"]
        self.assertLess(max(p1_speeds), 1.0)
        self.assertLess(p1_dist, 0.5)

        # Running Player 2 (true 18.0 km/h for 3.16s = 15.8m) must match closely
        p2_mid_speed = tracks["players"][40][2]["speed"]
        p2_dist = tracks["players"][-1][2]["distance"]
        self.assertAlmostEqual(p2_mid_speed, 18.0, delta=1.2)
        self.assertAlmostEqual(p2_dist, 15.8, delta=1.5)

    def test_does_not_overwrite_calibrated_homography_tracks(self):
        tracks, _ = self._build_synthetic_scene(n_frames=30)
        for row in tracks["players"]:
            for info in row.values():
                info["position_transformed"] = [50.0, 34.0]
        res = apply_single_view_metrology_fallback(tracks, fps=25.0, frame_w=1920, frame_h=1080)
        self.assertFalse(res["applied"])
        self.assertEqual(res["reason"], "homography_sufficient")

    def test_activates_at_60_percent_uncalibrated_and_skips_at_15_percent(self):
        # 60% uncalibrated (only 40% calibrated) -> activates metrology fallback
        tracks_60, cam_60 = self._build_synthetic_scene(n_frames=50, cam_pan_x_per_frame=2.0)
        for fi, row in enumerate(tracks_60["players"]):
            if fi < 20:
                for info in row.values():
                    info["position_transformed"] = [52.5, 34.0]
        res_60 = apply_single_view_metrology_fallback(
            tracks_60, fps=25.0, frame_w=1920, frame_h=1080, camera_steps=cam_60, cam_stride=3,
        )
        self.assertTrue(res_60["applied"])

        # 15% uncalibrated (85% calibrated) -> keeps homography untouched
        tracks_15, cam_15 = self._build_synthetic_scene(n_frames=40, cam_pan_x_per_frame=2.0)
        for fi, row in enumerate(tracks_15["players"]):
            if fi < 34:
                for info in row.values():
                    info["position_transformed"] = [52.5, 34.0]
        res_15 = apply_single_view_metrology_fallback(
            tracks_15, fps=25.0, frame_w=1920, frame_h=1080, camera_steps=cam_15, cam_stride=3,
        )
        self.assertFalse(res_15["applied"])
        self.assertEqual(res_15["reason"], "homography_sufficient")

    def test_samurai_target_kinematics_metrology_rescues_uncalibrated_clip(self):
        from server.pipeline.single_view_metrology import project_target_kinematics_metrology

        tracks, cam_steps = self._build_synthetic_scene(n_frames=80, cam_pan_x_per_frame=2.5)
        met = apply_single_view_metrology_fallback(
            tracks, fps=25.0, frame_w=1920, frame_h=1080, camera_steps=cam_steps, cam_stride=3,
        )
        self.assertTrue(met["applied"])

        # Extract player 2's boxes as SAMURAI (x, y, w, h) continuous target trajectory (5 m/s = 18 km/h for 3.16s = 15.8m)
        samurai_bboxes = {}
        for fi, row in enumerate(tracks["players"]):
            bb = row[2]["bbox"]
            samurai_bboxes[fi] = (bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1])

        t_pos, t_sum = project_target_kinematics_metrology(
            samurai_bboxes, met, match_ranges=[(0, 80)], fps=25.0
        )
        self.assertEqual(len(t_pos), 80)
        self.assertIsNotNone(t_sum)
        self.assertEqual(t_sum["kinematics_source"], "samurai_single_view_metrology")
        self.assertEqual(t_sum["calibration_tier"], "REDUCED_ACCURACY")
        self.assertIsNone(t_sum["max_speed_unavailable_reason"])
        self.assertIsNone(t_sum["distance_unavailable_reason"])
        self.assertAlmostEqual(t_sum["total_distance_m"], 15.8, delta=2.5)
        self.assertAlmostEqual(t_sum["max_speed_kmh"], 18.0, delta=2.5)


if __name__ == "__main__":
    unittest.main()
