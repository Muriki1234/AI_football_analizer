import numpy as np
from server.pipeline.coach_intelligence import (
    refine_referee_and_goalkeeper_teams,
    compute_coach_review_package,
)


class _DummyClassifier:
    def __init__(self, assignments):
        self.team_assignments = assignments


def test_referee_excluded_and_goalkeeper_assigned_by_goal_half():
    # Team 1 defends left (x ~ 25..45), Team 2 defends right (x ~ 60..80)
    # pid 99 is GK near left goal (x=8m) even though color classifier guessed team 2
    # pid 88 is GK near right goal (x=98m) even though color classifier guessed team 1
    # pid 77 is Referee in midfield (x=52m) with is_referee=True
    players_frames = []
    for _ in range(10):
        frame = {
            1: {"position_transformed": [30.0, 20.0], "bbox": [300, 300, 340, 380]},
            2: {"position_transformed": [35.0, 45.0], "bbox": [350, 300, 390, 380]},
            3: {"position_transformed": [68.0, 22.0], "bbox": [1100, 300, 1140, 380]},
            4: {"position_transformed": [74.0, 48.0], "bbox": [1200, 300, 1240, 380]},
            99: {"position_transformed": [8.0, 34.0], "bbox": [80, 300, 120, 380]},
            88: {"position_transformed": [98.0, 34.0], "bbox": [1800, 300, 1840, 380]},
            77: {"position_transformed": [52.0, 36.0], "bbox": [940, 300, 980, 380]},
        }
        players_frames.append(frame)

    tracks = {"players": players_frames}
    pft = {1: 1, 2: 1, 3: 2, 4: 2, 99: 2, 88: 1, 77: 1}
    clf = _DummyClassifier({
        1: {"team_id": 1, "is_referee": False, "is_goalkeeper": False},
        2: {"team_id": 1, "is_referee": False, "is_goalkeeper": False},
        3: {"team_id": 2, "is_referee": False, "is_goalkeeper": False},
        4: {"team_id": 2, "is_referee": False, "is_goalkeeper": False},
        99: {"team_id": 2, "is_referee": False, "is_goalkeeper": True},
        88: {"team_id": 1, "is_referee": True, "is_goalkeeper": False},  # black-kit GK near right goal!
        77: {"team_id": 1, "is_referee": True, "is_goalkeeper": False},
    })

    diag = refine_referee_and_goalkeeper_teams(tracks, pft, team_classifier=clf)
    assert pft[99] == 1  # left GK -> Team 1
    assert pft[88] == 2  # right black-kit GK -> Team 2 (not referee!)
    assert pft[77] == 0  # midfield referee -> excluded (team 0)
    assert tracks["player_roles"][99] == "goalkeeper"
    assert tracks["player_roles"][88] == "goalkeeper"
    assert tracks["player_roles"][77] == "referee"
    assert diag["referees_excluded"] == 1
    assert diag["goalkeepers_assigned"] == 2


def test_coach_review_package_shape_zones_and_clips():
    fps = 10.0
    n = 150  # 15 seconds
    players_frames = []
    ball_frames = []
    team_control = []
    tracked_bboxes = {}
    target_positions = {}

    for i in range(n):
        # Team 1 stretched 20m..65m (45m length -> triggers compactness drill!)
        # Team 2 compact 60m..85m (25m length)
        pframe = {
            1: {"team": 1, "position_transformed": [18.0, 15.0], "bbox": [200, 200, 240, 280], "has_ball": (20 <= i <= 35)},
            2: {"team": 1, "position_transformed": [30.0, 30.0], "bbox": [300, 200, 340, 280]},
            3: {"team": 1, "position_transformed": [48.0, 45.0], "bbox": [500, 200, 540, 280]},
            4: {"team": 1, "position_transformed": [70.0, 55.0], "bbox": [650, 200, 690, 280]},
            9: {"team": 1, "position_transformed": [66.0, 25.0], "bbox": [620, 200, 660, 280]},
            5: {"team": 2, "position_transformed": [60.0, 18.0], "bbox": [1100, 200, 1140, 280]},
            6: {"team": 2, "position_transformed": [68.0, 32.0], "bbox": [1200, 200, 1240, 280]},
            7: {"team": 2, "position_transformed": [76.0, 46.0], "bbox": [1300, 200, 1340, 280]},
            8: {"team": 2, "position_transformed": [85.0, 56.0], "bbox": [1400, 200, 1440, 280]},
        }
        players_frames.append(pframe)
        tracked_bboxes[i] = [200.0, 200.0, 40.0, 80.0]
        # Sprint between frames 80..95 (~7 m/s = 25.2 km/h)
        tx = 20.0 + (0.7 * (i - 80) if 80 <= i <= 95 else (10.5 if i > 95 else 0.0))
        target_positions[i] = (tx, 20.0)

        # Ball enters right penalty box at frame 110
        bx = 92.0 if i >= 110 else (22.0 if i < 60 else 55.0)
        ball_frames.append({1: {"position_transformed": [bx, 34.0]}})
        # Team 1 controls 0..49, turnover to Team 2 at frame 50 (in Team 1 defensive third!)
        team_control.append(1 if i < 50 else 2)

    tracks = {"players": players_frames, "ball": ball_frames}
    pkg = compute_coach_review_package(
        tracks, tracked_bboxes, team_control, fps=fps, target_positions=target_positions
    )

    assert pkg["team_shape"]["team1"]["compactness_length_m"] > 38.0
    assert pkg["team_shape"]["team2"]["compactness_length_m"] < 30.0
    assert pkg["attacking_zones"]["team1"]["thirds_pct"]["defensive"] > 50.0

    clip_types = {c["type"] for c in pkg["coach_clips"]}
    assert "turnover" in clip_types
    assert "player_touch" in clip_types
    assert "sprint_burst" in clip_types
    assert "box_entry" in clip_types
    assert any(tf["category"] == "compactness" for tf in pkg["training_focus"])

    pp = pkg["player_profile"]
    assert pp is not None
    assert pp["thirds_pct"] is not None
    assert pp["channels_pct"] is not None
    assert pp["touches_count"] >= 1
    assert pp["sprints_count"] >= 1
    assert len(pp["positioning_feedback"]) >= 1


def test_coach_mode_without_target_player():
    fps = 10.0
    n = 150
    players_frames = []
    ball_frames = []
    team_control = []

    for i in range(n):
        pframe = {
            1: {"team": 1, "position_transformed": [20.0, 15.0], "bbox": [200, 200, 240, 280]},
            2: {"team": 1, "position_transformed": [34.0, 30.0], "bbox": [300, 200, 340, 280]},
            3: {"team": 1, "position_transformed": [48.0, 45.0], "bbox": [500, 200, 540, 280]},
            4: {"team": 1, "position_transformed": [64.0, 55.0], "bbox": [650, 200, 690, 280]},
            5: {"team": 2, "position_transformed": [60.0, 18.0], "bbox": [1100, 200, 1140, 280]},
            6: {"team": 2, "position_transformed": [68.0, 32.0], "bbox": [1200, 200, 1240, 280]},
            7: {"team": 2, "position_transformed": [76.0, 46.0], "bbox": [1300, 200, 1340, 280]},
            8: {"team": 2, "position_transformed": [85.0, 56.0], "bbox": [1400, 200, 1440, 280]},
        }
        players_frames.append(pframe)
        bx = 92.0 if i >= 110 else (22.0 if i < 60 else 55.0)
        ball_frames.append({1: {"position_transformed": [bx, 34.0]}})
        team_control.append(1 if i < 50 else 2)

    tracks = {"players": players_frames, "ball": ball_frames}
    pkg = compute_coach_review_package(tracks, {}, team_control, fps=fps, target_positions=None)
    assert pkg["player_profile"] is None
    assert pkg["team_shape"] is not None
    clip_types = {c["type"] for c in pkg["coach_clips"]}
    assert "turnover" in clip_types
    assert "box_entry" in clip_types
