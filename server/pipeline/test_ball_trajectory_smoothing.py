"""Ball jitter suppression: one-frame spikes are removed, genuine kicks are preserved."""
import unittest

import numpy as np

from server.pipeline.ball_trajectory_physics_interpolator import (
    BallTrajectoryPhysicsInterpolator,
    resolve_global_ball_trajectory,
    smooth_ball_trajectory,
    stabilize_pitch_ball_trajectory,
)


def _track(centres, size=12.0):
    rows = []
    for c in centres:
        if c is None:
            rows.append({})
        else:
            rows.append({1: {"bbox": [c[0] - size / 2, c[1] - size / 2,
                                      c[0] + size / 2, c[1] + size / 2],
                             "interpolated": False}})
    return rows


def _centres(rows):
    out = []
    for r in rows:
        b = r[1]["bbox"]
        out.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    return np.array(out)


class BallSmoothingTests(unittest.TestCase):
    def test_single_frame_spike_is_removed(self):
        pts = [(100.0 + 4.0 * i, 300.0) for i in range(30)]
        clean = np.array(pts)
        pts[15] = (pts[15][0] + 70.0, pts[15][1] - 60.0)  # isolated detector spike
        out = smooth_ball_trajectory(_track(pts))
        c = _centres(out)
        self.assertLess(np.hypot(*(c[15] - clean[15])), 8.0)
        self.assertTrue(out[15][1].get("jitter_corrected"))

    def test_gaussian_jitter_shrinks(self):
        rng = np.random.default_rng(3)
        base = np.stack([np.linspace(100, 400, 60), np.full(60, 250.0)], axis=1)
        noisy = base + rng.normal(0, 4.0, base.shape)
        out = smooth_ball_trajectory(_track([tuple(p) for p in noisy]))
        before = np.abs(np.diff(noisy[:, 1])).mean()
        after = np.abs(np.diff(_centres(out)[:, 1])).mean()
        self.assertLess(after, before * 0.6)

    def test_real_kick_acceleration_is_not_flattened(self):
        # ball rolls slowly, then is kicked: speed jumps 2 -> 25 px/frame and stays fast
        xs = np.concatenate([100 + 2.0 * np.arange(15), 128 + 25.0 * np.arange(1, 16)])
        out = smooth_ball_trajectory(_track([(x, 300.0) for x in xs]))
        c = _centres(out)
        self.assertGreater(c[-1][0] - c[-6][0], 5 * 25.0 * 0.85)  # still moving fast at the end
        self.assertAlmostEqual(c[-1][0], xs[-1], delta=20.0)

    def test_gaps_and_short_runs_untouched(self):
        pts = [(10, 10), (12, 10), None, None, (20, 10), (22, 10)]
        rows = _track(pts)
        out = smooth_ball_trajectory(rows)
        self.assertEqual(out[0][1]["bbox"], _track([(10, 10)])[0][1]["bbox"])
        self.assertEqual(out[2], {})

    def test_interpolator_end_to_end_reduces_step_variance(self):
        rng = np.random.default_rng(7)
        centres = [(200 + 3.0 * i + rng.normal(0, 3), 400 + rng.normal(0, 3)) for i in range(60)]
        for i in (20, 21, 40):
            centres[i] = None
        rows = _track(centres)
        out = BallTrajectoryPhysicsInterpolator(max_dropout_gap=8).interpolate_ball_trajectory(rows, len(rows))
        c = _centres([r for r in out if r])
        self.assertLess(np.abs(np.diff(c[:, 1])).mean(), 3.0)

    def test_global_resolver_rejects_sideline_clutter_and_false_teleport(self):
        # True ball moves smoothly from x=500..950 at y=600 (stride 3), with a 12-frame occlusion
        # at f=30..42 while a static sideline spare ball sits at (1950, 470, conf=0.28) all along
        # AND a 1-frame false positive fires at f=15 at (1400, 390, conf=0.52).
        raw = {}
        for f in range(0, 63, 3):
            cands = [{"bbox": [1944.0, 464.0, 1956.0, 476.0], "confidence": 0.28, "source_frame": f}]
            if not (30 <= f <= 39):
                bx = 500.0 + 7.5 * f
                cands.append({"bbox": [bx - 6.0, 594.0, bx + 6.0, 606.0], "confidence": 0.68, "source_frame": f})
            if f == 15:
                cands.append({"bbox": [1394.0, 384.0, 1406.0, 396.0], "confidence": 0.52, "source_frame": f})
            raw[f] = cands

        resolved = resolve_global_ball_trajectory(raw, total_frames=65)
        for fi, r in enumerate(resolved):
            if r and 1 in r:
                cx = 0.5 * (r[1]["bbox"][0] + r[1]["bbox"][2])
                # Never hijacked by sideline spare ball at x=1950 or f=15 spike at x=1400
                self.assertLess(cx, 1100.0, f"Teleported at frame {fi} to cx={cx}")

    def test_interpolator_never_bridges_across_segment_break(self):
        rows = [{} for _ in range(30)]
        for f in range(0, 8):
            rows[f] = {1: {"bbox": [100.0 + 4 * f, 500.0, 112.0 + 4 * f, 512.0], "confidence": 0.7}}
        # Gap of 5 frames, but 900px away -> separate segment, MUST NOT interpolate fake flying ball across f=8..11
        for f in range(12, 20):
            rows[f] = {1: {"bbox": [1000.0 + 4 * f, 500.0, 1012.0 + 4 * f, 512.0], "confidence": 0.7}}
        out = BallTrajectoryPhysicsInterpolator(max_dropout_gap=9).interpolate_ball_trajectory(rows, 30)
        for f in range(8, 12):
            self.assertEqual(out[f], {})

    def test_stabilize_pitch_ball_bridges_airborne_touchline_saturation(self):
        ball = [{} for _ in range(30)]
        for f in range(30):
            x_m = 20.0 + 0.6 * f
            # Simulate airborne horizon saturation at f=10..15 shooting y_m to 1.0m
            y_m = 1.0 if (10 <= f <= 15) else 25.0
            ball[f] = {
                1: {
                    "position_transformed": [x_m, y_m],
                    "position_minimap": [(x_m + 7.5) * 100.0, (y_m + 1.0) * 100.0],
                    "coordinate_space": "single_view_metrology",
                }
            }
        tracks = {"ball": ball}
        info = stabilize_pitch_ball_trajectory(tracks, fps=30.0)
        self.assertGreater(info["airborne_bridged"], 0)
        for f in range(10, 16):
            self.assertGreater(tracks["ball"][f][1]["position_transformed"][1], 20.0)


if __name__ == "__main__":
    unittest.main()
