"""The scorer and the video reader: both decide what every accuracy figure means."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from eval.evaluate import score_ball, score_passes, score_people, score_possession
from src.pipeline.video import Video, frame_step
from src.tracking.identity import GOALKEEPER, PLAYER, REFEREE


@pytest.mark.parametrize("fps, step", [(24, 1), (25, 1), (29.97, 1), (50, 2), (59.94, 2), (120, 4)])
def test_high_frame_rates_are_thinned(fps, step):
    assert frame_step(fps) == step


def test_video_yields_every_second_frame_at_60_fps(tmp_path):
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 60, (64, 48))
    for i in range(11):
        writer.write(np.full((48, 64, 3), i * 20, np.uint8))
    writer.release()
    video = Video(path)
    shades = [round(f.mean() / 20) for f in video.frames()]
    assert shades == [0, 2, 4, 6, 8, 10]
    assert video.frame_count == 6
    assert video.fps == 30


def test_missing_video_is_reported():
    with pytest.raises(FileNotFoundError):
        Video("does_not_exist.mp4")


def test_ball_tolerance_scales_and_frames_follow_the_step():
    ball = [None, SimpleNamespace(image=np.array([112.0, 100.0]))]
    analysis = SimpleNamespace(ball=ball)
    rows = [{"frame": "2", "ball_x": "100", "ball_y": "100"},    # record 1, 12 px away
            {"frame": "0", "ball_x": "100", "ball_y": "100"},    # nothing found
            {"frame": "0", "ball_x": "", "ball_y": ""}]          # not judged
    assert score_ball(rows, analysis, step=2, scale=1.0) == [(2, True), (0, False)]
    assert score_ball(rows, analysis, step=2, scale=720 / 1080) == [(2, False), (0, False)]


def test_possession_ignores_unjudged_frames():
    analysis = SimpleNamespace(possession=[SimpleNamespace(team=1), SimpleNamespace(team=-1)])
    rows = [{"frame": "0", "possession": "right"}, {"frame": "1", "possession": "left"},
            {"frame": "1", "possession": ""}]
    assert score_possession(rows, analysis, step=1) == [(0, True), (1, False)]


def test_people_need_the_right_role_and_team():
    boxes = np.array([[0, 0, 20, 50], [100, 0, 120, 50], [200, 0, 220, 50]], float)
    analysis = SimpleNamespace(
        records=[SimpleNamespace(boxes=boxes)],
        players=[SimpleNamespace(role=PLAYER, team=0, detections={0: 0}),
                 SimpleNamespace(role=GOALKEEPER, team=1, detections={0: 1}),
                 SimpleNamespace(role=REFEREE, team=-1, detections={0: 2})])
    rows = [{"frame": "0", "x": x, "y": "50", "role": role} for x, role in (
        ("10", "left"), ("110", "right_keeper"), ("210", "right"), ("400", "referee"))]
    scores = score_people(rows, analysis, step=1, scale=1.0)
    assert scores == {"outfield": [(0, True), (0, False)],   # a referee is not a player
                      "keeper": [(0, True)],
                      "referee": [(0, False)]}               # nobody tracked there


def test_passes_are_matched_once_and_false_ones_listed():
    from src.analytics.events import PASS, Event

    def detected(frame, team, complete=True):
        return Event(PASS, frame, team, 1, np.zeros(2), np.ones(2), frame + 10, complete)

    analysis = SimpleNamespace(fps=25.0, events=[detected(100, 0), detected(300, 1, False),
                                                 detected(400, 0), detected(550, 0), detected(900, 0)])
    rows = [dict(zip(("kind", "frame", "end_frame", "team", "complete"), r)) for r in (
        ("checked", "0", "600", "", ""), ("unclear", "500", "600", "", ""),
        ("pass", "105", "", "left", "yes"), ("pass", "112", "", "left", "yes"),
        ("pass", "298", "", "right", "yes"))]
    found, outcome, false = score_passes(rows, analysis, step=1)
    assert found == [(105, True), (112, False), (298, True)]
    assert outcome == [(105, True), (298, False)]
    assert false == [400]                       # 550 is unclear, 900 wasn't checked
