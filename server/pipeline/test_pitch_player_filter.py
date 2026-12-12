"""Unit tests for pitch_player_filter.py (spectators, off-pitch, GK protection, referees)."""

import unittest
import numpy as np

from server.pipeline.pitch_player_filter import (
    filter_off_pitch_players,
    fit_perspective_height_model,
)


def _make_green_frame(w: int = 1000, h: int = 600, dirt_x_start: int = 760) -> np.ndarray:
    """Synthetic pitch frame: green grass left of dirt_x_start, brown dirt on right edge."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :dirt_x_start] = (40, 145, 50)   # BGR green turf
    frame[:, dirt_x_start:] = (50, 75, 120)   # BGR brown dirt
    return frame


class TestPitchPlayerFilter(unittest.TestCase):
    def test_aspect_ratio_and_micro_box_removed(self):
        tracks = {
            "players": [
                {
                    1: {"bbox": [300.0, 200.0, 330.0, 280.0]},   # normal player (w=30, h=80)
                    2: {"bbox": [800.0, 300.0, 860.0, 325.0]},   # horizontal sports bag (w=60, h=25)
                    3: {"bbox": [400.0, 100.0, 404.0, 106.0]},   # micro box (h=6)
                }
            ],
            "referees": [{1: {"bbox": [500.0, 200.0, 530.0, 280.0]}}],
        }
        diag = filter_off_pitch_players(tracks, frame_w=1000, frame_h=600)
        self.assertIn(1, tracks["players"][0])
        self.assertNotIn(2, tracks["players"][0])
        self.assertNotIn(3, tracks["players"][0])
        # Referees are untouched
        self.assertIn(1, tracks["referees"][0])
        self.assertEqual(diag["reasons"]["aspect_or_micro_box"], 2)

    def test_homography_off_pitch_removed_while_on_pitch_kept(self):
        tracks = {
            "players": [
                {
                    1: {"bbox": [300.0, 200.0, 330.0, 280.0], "on_pitch": True, "raw_pitch_position": [60.0, 35.0]},
                    2: {"bbox": [600.0, 120.0, 625.0, 190.0], "on_pitch": False, "raw_pitch_position": [60.0, -8.5]},
                }
                for _ in range(5)
            ]
        }
        diag = filter_off_pitch_players(tracks, frame_w=1000, frame_h=600)
        for row in tracks["players"]:
            self.assertIn(1, row)
            self.assertNotIn(2, row)
        self.assertGreaterEqual(diag["reasons"]["homography_off_pitch"], 5)

    def test_perspective_height_regression_rejects_above_horizon_and_tiny_artifacts(self):
        # True linear model: h(y) = 0.35 * (y - 100) => y_horizon = 100
        rows = []
        for fi in range(30):
            row = {}
            for idx, fy in enumerate(np.linspace(220.0, 560.0, 10)):
                bh = 0.35 * (fy - 100.0)
                bw = bh * 0.40
                cx = 150.0 + idx * 70.0
                row[idx + 1] = {"bbox": [cx - bw / 2, fy - bh, cx + bw / 2, fy]}
            # Distant bystander above horizon (fy=95)
            row[99] = {"bbox": [50.0, 65.0, 62.0, 95.0]}
            # Tiny ad-board artifact at fy=500 (expected h=140, actual h=30)
            row[98] = {"bbox": [500.0, 470.0, 515.0, 500.0]}
            rows.append(row)
        tracks = {"players": rows}
        hm = fit_perspective_height_model(tracks["players"])
        self.assertIsNotNone(hm)
        self.assertAlmostEqual(hm.y_horizon, 100.0, delta=5.0)
        self.assertGreater(hm.r2, 0.95)

        diag = filter_off_pitch_players(tracks, frame_w=1000, frame_h=600)
        self.assertNotIn(99, tracks["players"][0])
        self.assertNotIn(98, tracks["players"][0])
        self.assertIn(1, tracks["players"][0])
        self.assertGreater(diag["reasons"]["perspective_height_outlier"], 0)

    def test_spectators_on_dirt_and_edge_cluster_removed_but_goalkeeper_preserved(self):
        frame = _make_green_frame(w=1000, h=600, dirt_x_start=760)
        n = 50
        rows = []
        for fi in range(n):
            row = {
                # Active running field player (moves across turf)
                1: {"bbox": [300.0 + fi * 2.0, 320.0, 330.0 + fi * 2.0, 400.0]},
                # Stationary goalkeeper (isolated on turf, distinct GK kit team=0!)
                10: {"bbox": [180.0, 260.0, 210.0, 340.0]},
                # Spectator standing on dirt on far right
                20: {"bbox": [820.0, 380.0, 860.0, 490.0]},
                # Clustered stationary spectators near right touchline (just touching grass/dirt border)
                21: {"bbox": [725.0, 390.0, 760.0, 500.0]},
                22: {"bbox": [740.0, 400.0, 775.0, 510.0]},
                23: {"bbox": [715.0, 410.0, 750.0, 520.0]},
            }
            rows.append(row)

        tracks = {"players": rows}
        teams = {1: 1, 10: 0, 20: 0, 21: 0, 22: 0, 23: 0}
        frame_dict = {0: frame, 25: frame, 49: frame}

        diag = filter_off_pitch_players(
            tracks, frame_dict=frame_dict, frame_w=1000, frame_h=600,
            team_assignments=teams, fps=25.0,
        )
        # Field player and isolated stationary goalkeeper MUST both survive!
        self.assertIn(1, tracks["players"][0])
        self.assertIn(10, tracks["players"][0])
        # Dirt spectator and right-edge spectator cluster MUST be removed!
        self.assertNotIn(20, tracks["players"][0])
        self.assertNotIn(21, tracks["players"][0])
        self.assertNotIn(22, tracks["players"][0])
        self.assertNotIn(23, tracks["players"][0])
        self.assertGreater(diag["removed_tracklets"], 0)

    def test_real_players_kneeling_zoomed_or_edge_clipped_preserved(self):
        """Tightened Stage 1/2 must not drop kneeling players, bottom-edge clipped players, or zoomed on_pitch=True players."""
        rows = []
        for _ in range(30):
            row = {}
            for idx, fy in enumerate(np.linspace(220.0, 560.0, 10)):
                bh = 0.35 * (fy - 100.0)
                bw = bh * 0.40
                cx = 150.0 + idx * 70.0
                row[idx + 1] = {"bbox": [cx - bw / 2, fy - bh, cx + bw / 2, fy]}
            # Kneeling player (~0.50 * expected height at fy=400 -> exp_h=105, actual=52)
            row[50] = {"bbox": [300.0, 348.0, 330.0, 400.0]}
            # Bottom-edge clipped player (y2=599 near frame_h=600, cropped width>height*1.35)
            row[51] = {"bbox": [450.0, 569.0, 495.0, 599.0]}
            # Zoomed on_pitch=True player (2.1x global model height)
            row[52] = {"bbox": [520.0, 180.0, 560.0, 300.0], "on_pitch": True}
            rows.append(row)
        tracks = {"players": rows}
        filter_off_pitch_players(tracks, frame_w=1000, frame_h=600)
        self.assertIn(50, tracks["players"][0])
        self.assertIn(51, tracks["players"][0])
        self.assertIn(52, tracks["players"][0])


if __name__ == "__main__":
    unittest.main()
