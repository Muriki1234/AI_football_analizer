import unittest

import numpy as np
import supervision as sv

from server.pipeline.analysis_core import Tracker, YOLO_DETECTION_STRIDE


def detections(*entries):
    return sv.Detections(
        xyxy=np.array([bbox for bbox, _ in entries], dtype=float).reshape(-1, 4),
        confidence=np.full(len(entries), 0.9),
        class_id=np.array([class_id for _, class_id in entries], dtype=int),
    )


class RefereeClassContinuityTest(unittest.TestCase):
    def test_short_class_flip_does_not_remove_nearby_player_or_keep_stale_referee(self):
        tracker = Tracker()
        tracker.referee_id = 2
        stride = YOLO_DETECTION_STRIDE
        for index, x in enumerate((100, 104)):
            referee = detections(([x, 80, x + 24, 145], 2))
            tracker._remove_recent_referees(referee, sv.Detections.empty(), index * stride)

        players = detections(([108, 80, 132, 145], 0), ([125, 80, 149, 145], 0))
        accepted = tracker._remove_recent_referees(players, players, 2 * stride)
        np.testing.assert_array_equal(accepted.xyxy, players.xyxy[1:])

        accepted_after_gap = tracker._remove_recent_referees(players, players, 8 * stride)
        np.testing.assert_array_equal(accepted_after_gap.xyxy, players.xyxy)

    def test_one_referee_observation_does_not_exclude_a_future_player(self):
        tracker = Tracker()
        tracker.referee_id = 2
        box = [100, 80, 124, 145]
        tracker._remove_recent_referees(detections((box, 2)), sv.Detections.empty(), 0)
        player = detections((box, 0))
        self.assertEqual(len(tracker._remove_recent_referees(player, player, YOLO_DETECTION_STRIDE)), 1)
