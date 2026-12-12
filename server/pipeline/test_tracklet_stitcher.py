"""Unit tests for tracklet_stitcher.py (Re-ID stitching, Lab color guard, non-overlap)."""

import unittest
import numpy as np

from server.pipeline.tracklet_stitcher import stitch_fragmented_tracklets


class TestTrackletStitcher(unittest.TestCase):
    def test_stitches_fragmented_same_player_chain_and_interpolates_short_gap(self):
        # Track 1 runs frames 0..10, disappears for 6 frames, resumes as Track 2 at 17..25,
        # disappears for 8 frames, resumes as Track 3 at 34..40.
        n = 42
        players = [{} for _ in range(n)]
        for f in range(0, 11):
            x = 100.0 + f * 3.0
            players[f][1] = {"bbox": [x - 15, 220.0, x + 15, 300.0], "track_id": 1}
        for f in range(17, 26):
            x = 100.0 + f * 3.0
            players[f][2] = {"bbox": [x - 15, 220.0, x + 15, 300.0], "track_id": 2}
        for f in range(34, 41):
            x = 100.0 + f * 3.0
            players[f][3] = {"bbox": [x - 15, 220.0, x + 15, 300.0], "track_id": 3}

        tracks = {"players": players}
        labs = {
            1: np.array([180.0, 130.0, 175.0]),
            2: np.array([182.0, 128.0, 172.0]),
            3: np.array([178.0, 132.0, 176.0]),
        }
        res = stitch_fragmented_tracklets(tracks, max_gap_frames=30, max_interp_gap=10, tracklet_lab_colors=labs)
        self.assertEqual(res["ids_before"], 3)
        self.assertEqual(res["ids_after"], 1)
        self.assertEqual(res["merges_performed"], 2)
        # Bridged gap frame 13 must be interpolated under canonical ID 1
        self.assertIn(1, tracks["players"][13])
        self.assertTrue(tracks["players"][13][1]["interpolated"])
        self.assertIn(1, tracks["players"][38])

    def test_does_not_merge_opposing_team_kits(self):
        n = 30
        players = [{} for _ in range(n)]
        for f in range(0, 10):
            players[f][1] = {"bbox": [200.0, 220.0, 230.0, 300.0], "track_id": 1}
        for f in range(14, 24):
            players[f][2] = {"bbox": [205.0, 220.0, 235.0, 300.0], "track_id": 2}

        tracks = {"players": players}
        # Yellow vs deep blue (> 80 Delta E)
        labs = {
            1: np.array([210.0, 120.0, 195.0]),
            2: np.array([95.0, 145.0, 75.0]),
        }
        res = stitch_fragmented_tracklets(tracks, tracklet_lab_colors=labs, max_color_delta_e=28.0)
        self.assertEqual(res["merges_performed"], 0)
        self.assertEqual(res["ids_after"], 2)

    def test_never_merges_overlapping_tracks(self):
        n = 20
        players = [{} for _ in range(n)]
        for f in range(0, 15):
            players[f][1] = {"bbox": [200.0, 220.0, 230.0, 300.0], "track_id": 1}
        for f in range(10, 20):
            players[f][2] = {"bbox": [205.0, 220.0, 235.0, 300.0], "track_id": 2}
        tracks = {"players": players}
        res = stitch_fragmented_tracklets(tracks)
        self.assertEqual(res["merges_performed"], 0)


if __name__ == "__main__":
    unittest.main()
