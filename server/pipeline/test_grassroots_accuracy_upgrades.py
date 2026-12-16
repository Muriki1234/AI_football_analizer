"""Edge-case unit tests for grassroots accuracy upgrades:
- Referee-player overlap suppression in Tracker._process_detections
- Dual-threshold spatiotemporal ball tracking + anti-teleport confirmation
- Collective coherent pitch-frame drift suppression in RobustKinematicSpeedEstimator
- 4-point intersections_reference mode and high-res click tolerance in calibration_repair
"""

import unittest
import numpy as np
import supervision as sv

from server.pipeline.analysis_core import Tracker
from server.pipeline.speed_kinematics_filter import RobustKinematicSpeedEstimator
try:
    from server.pipeline.calibration_repair import validate_request, landmarks
except ImportError:
    validate_request = None
    landmarks = None


class TestTrackerRefereeAndBallAccuracy(unittest.TestCase):
    def _make_tracker(self):
        t = Tracker()
        t.class_names = {0: "Player", 1: "Ball", 2: "Referee"}
        t.player_id = 0
        t.ball_id = 1
        t.referee_id = 2
        return t

    def test_referee_overlap_suppressed_from_players(self):
        tracker = self._make_tracker()
        tracks = {"players": [{} for _ in range(9)], "referees": [{} for _ in range(9)], "ball": [{} for _ in range(9)]}
        # Frames 0, 3, 6 (confirmed across both supervision 0.25.x and 0.30.x ByteTrack):
        # one real player at x=100, and one referee at x=400 that YOLO also emitted as a Player box
        ds = sv.Detections(
            xyxy=np.array([
                [100.0, 200.0, 140.0, 300.0],  # real player
                [400.0, 200.0, 440.0, 300.0],  # duplicate player box on referee
                [402.0, 201.0, 439.0, 299.0],  # strong referee box (IoU > 0.85)
            ], dtype=np.float32),
            confidence=np.array([0.85, 0.72, 0.78], dtype=np.float32),
            class_id=np.array([0, 0, 2], dtype=int),
        )
        tracker._process_detections(ds, 0, tracks)
        tracker._process_detections(ds, 3, tracks)
        tracker._process_detections(ds, 6, tracks)
        # Only 1 real player tracked, referee recorded separately
        self.assertEqual(len(tracks["players"][6]), 1)
        self.assertEqual(len(tracks["referees"][6]), 1)
        kept_box = next(iter(tracks["players"][6].values()))["bbox"]
        self.assertLess(kept_box[0], 200.0)

    def test_dual_threshold_ball_hysteresis_and_anti_teleport(self):
        tracker = self._make_tracker()
        tracks = {"players": [{} for _ in range(25)], "referees": [{} for _ in range(25)], "ball": [{} for _ in range(25)]}

        # Frame 0: cold low-conf ball (0.14 < 0.20) must NOT initialize track
        ds0 = sv.Detections(
            xyxy=np.array([[200.0, 300.0, 212.0, 312.0]], dtype=np.float32),
            confidence=np.array([0.14], dtype=np.float32),
            class_id=np.array([1], dtype=int),
        )
        tracker._process_detections(ds0, 0, tracks)
        self.assertNotIn(1, tracks["ball"][0])

        # Frame 3: high-conf ball (0.35 >= 0.20) initializes track at (206, 306)
        ds3 = sv.Detections(
            xyxy=np.array([[200.0, 300.0, 212.0, 312.0]], dtype=np.float32),
            confidence=np.array([0.35], dtype=np.float32),
            class_id=np.array([1], dtype=int),
        )
        tracker._process_detections(ds3, 3, tracks)
        self.assertIn(1, tracks["ball"][3])

        # Frame 6: nearby low-conf ball (0.14) within kinematic gate MUST be accepted
        ds6 = sv.Detections(
            xyxy=np.array([[220.0, 305.0, 232.0, 317.0]], dtype=np.float32),
            confidence=np.array([0.14], dtype=np.float32),
            class_id=np.array([1], dtype=int),
        )
        tracker._process_detections(ds6, 6, tracks)
        self.assertIn(1, tracks["ball"][6])

        # Frame 9: isolated single-frame teleport (+700px away, billboard false positive) MUST be suppressed
        ds9 = sv.Detections(
            xyxy=np.array([[920.0, 100.0, 932.0, 112.0]], dtype=np.float32),
            confidence=np.array([0.30], dtype=np.float32),
            class_id=np.array([1], dtype=int),
        )
        tracker._process_detections(ds9, 9, tracks)
        self.assertNotIn(1, tracks["ball"][9])

        # Frame 12: confirmed second observation near (926, 106) -> genuine re-acquisition accepted
        ds12 = sv.Detections(
            xyxy=np.array([[940.0, 108.0, 952.0, 120.0]], dtype=np.float32),
            confidence=np.array([0.32], dtype=np.float32),
            class_id=np.array([1], dtype=int),
        )
        tracker._process_detections(ds12, 12, tracks)
        self.assertIn(1, tracks["ball"][12])


class TestCollectiveDriftAndManualCalibration(unittest.TestCase):
    def test_collective_homography_pan_drift_removed(self):
        # 10 stationary players suddenly experience a coherent +0.25 m/frame (+22.5 km/h at 25fps)
        # pitch-frame drift during frames 15..25 due to stale homography lag.
        fps = 25.0
        n = 40
        players = []
        for f in range(n):
            row = {}
            drift_x = max(0, min(f - 15, 10)) * 0.25
            for pid in range(1, 11):
                row[pid] = {"position_transformed": [20.0 + pid * 5.0 + drift_x, 30.0 + (pid % 3) * 8.0]}
            players.append(row)
        tracks = {"players": players}
        est = RobustKinematicSpeedEstimator(fps=fps)
        est.add_speed_and_distance_to_tracks(tracks)
        # Coherent drift must be removed so stationary players don't read 22.5 km/h fake sprints
        max_spd = max(tracks["players"][f][1]["speed"] for f in range(n))
        self.assertLess(max_spd, 4.0)

    @unittest.skipIf(validate_request is None, "calibration_repair module not present")
    def test_four_point_reference_only_and_high_res_tolerance(self):
        # 2166x1080 video with 4 intersections in intersections_reference mode -> REFERENCE_ONLY anchor
        pts_m = landmarks(105.0, 68.0)
        labels4 = ["left_far_corner", "right_far_corner", "right_near_corner", "left_near_corner"]
        rows4 = [
            dict(landmark=lb, u=(100.0 + pts_m[lb][0] * 18.0) / 2166.0, v=(100.0 + pts_m[lb][1] * 12.0) / 1080.0)
            for lb in labels4
        ]
        anchors, size = validate_request(
            dict(anchors=[dict(seconds=0, method="intersections_reference", points=rows4)]),
            total=300, fps=30.0, image_size=(2166, 1080),
        )
        self.assertEqual(len(anchors), 1)
        self.assertFalse(anchors[0].metric_verified)
        self.assertEqual(size, (105.0, 68.0))

        # 6 points on 2166x1080 with realistic 3.5px human click jitter on holdouts MUST pass now
        rows6 = list(rows4)
        for lb, jitter in [("halfway_far", 3.5), ("halfway_near", -3.0)]:
            rows6.append(dict(
                landmark=lb,
                u=(100.0 + pts_m[lb][0] * 18.0 + jitter) / 2166.0,
                v=(100.0 + pts_m[lb][1] * 12.0) / 1080.0,
                check=True,
            ))
        anchors6, _ = validate_request(
            dict(anchors=[dict(seconds=0, method="intersections", points=rows6)]),
            total=300, fps=30.0, image_size=(2166, 1080),
        )
        self.assertEqual(len(anchors6), 1)


if __name__ == "__main__":
    unittest.main()
