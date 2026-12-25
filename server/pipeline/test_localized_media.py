from unittest.mock import Mock
import numpy as np
import pytest
from . import localized_media as media
from .minimap_replay_generator import MinimapReplayGenerator, _mm_p2px
from .tasks import _finish_task


def test_report_languages_and_incomplete_generation():
    assert media.split_reports(
        "## 球队 [00:12]\n<!-- FOOTNOVA_EN -->\n## Team [00:12]"
    ) == {"zh": "## 球队 [00:12]", "en": "## Team [00:12]"}
    for invalid in ("缺少译文", "球队<!-- FOOTNOVA_EN -->Team 球队"):
        with pytest.raises(ValueError):
            media.split_reports(invalid)


def test_chart_translation_preserves_values_and_original(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    if not media.chinese_font():
        pytest.skip("CJK font unavailable")
    fig = Figure()
    ax = fig.subplots()
    ax.set_title("Team 1 7.5%")
    ax.bar(["Team 1", "Team 2"], [7.5, 0])
    outputs = []
    save = fig.savefig

    def record(path, **kwargs):
        save(path, **kwargs)
        outputs.append((ax.get_title(), [t.get_text() for t in ax.get_xticklabels()]))

    monkeypatch.setattr(fig, "savefig", record)
    media.save_chart(fig, tmp_path / "chart.png")
    assert outputs == [
        ("Team 1 7.5%", ["Team 1", "Team 2"]),
        ("一队 7.5%", ["一队", "二队"]),
    ]
    assert ax.get_title() == "Team 1 7.5%"
    assert (tmp_path / "chart.zh.png").stat().st_size > 0


def test_media_urls(tmp_path, monkeypatch):
    sm = Mock()
    sm.session_output_dir.return_value = tmp_path
    from server.storage import r2

    monkeypatch.setattr(
        r2, "upload_to_r2", lambda path, key: "https://example.invalid/" + key
    )
    for name in ("chart.png", "chart.zh.png"):
        (tmp_path / name).touch()
    _finish_task(sm, "s", "t", tmp_path / "chart.png", {"total": 3})
    result = sm.update_task.call_args.kwargs["result"]
    assert result["total"] == 3
    assert result["localized_urls"] == {
        "en": "https://example.invalid/s/chart.png",
        "zh": "https://example.invalid/s/chart.zh.png",
    }


def test_unknown_player_is_gray_and_replay_language_changes_only_badge():
    tracks = {
        "players": [{1: {"team": 0, "position_transformed": [50, 30]}}] * 3,
        "ball": [],
    }
    g = MinimapReplayGenerator(tracks, team_control=[0, 2, 0])
    en = g.render_frame(2)
    x, y = _mm_p2px([50, 30], g.width, g.height)
    assert tuple(en[y, x]) == (184, 163, 148)
    g.language = "zh"
    zh = g.render_frame(2)
    assert g._counts == (0, 1)
    assert np.array_equal(en[60:], zh[60:])
    if media.chinese_font():
        assert not np.array_equal(en, zh)


def test_bundle_normalizes_two_team_possession_to_100(tmp_path):
    from .match_report_bundle_packager import MatchReportBundlePackager

    manifest = MatchReportBundlePackager().build_manifest(
        "s",
        tmp_path,
        {},
        {
            "control_method": "visible_control",
            "team_control": np.array([2, 0, 1, 0, 2]),
            "segments": [{"type": "match", "start_frame": 1, "end_frame": 5}],
        },
    )
    assert manifest.executive_kpis["control_coverage_pct"] == 50
    assert manifest.executive_kpis["possession_pct"] == {
        "team1": 50.0,
        "team2": 50.0,
        "unknown": 0.0,
    }
