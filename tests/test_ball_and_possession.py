import numpy as np

from src.analytics.possession_tracker import assign_possession, possession_share
from src.tracking.ball_path import DETECTED, ESTIMATED, find_ball_path
from src.pitch.mapper import project
from tests.helpers import FPS, camera, record


def test_ignores_a_confident_false_ball():
    records = [record(balls=[(600 + 5 * i, 600, 0.4)] + ([(1500, 400, 0.9)] if i == 20 else []))
               for i in range(40)]
    path = find_ball_path(records, FPS)
    assert path[20].image[0] == 700


def test_fills_short_gaps_but_not_long_ones():
    def clip(gap):
        return [record(balls=[] if 20 <= i < 20 + gap else [(600 + 5 * i, 600, 0.6)])
                for i in range(100)]
    short = find_ball_path(clip(10), FPS)
    assert short[25].status == ESTIMATED and short[19].status == DETECTED
    np.testing.assert_allclose(short[25].image, (725, 600), atol=1)
    assert find_ball_path(clip(40), FPS)[40] is None


A, B = 1, 2


def possession(ball_x, a=10.0, b=30.0):
    balls = [None if x is None else np.array([x, 30.0]) for x in ball_x]
    people = {A: (0, np.array([a, 30.0])), B: (1, np.array([b, 30.0]))}
    return assign_possession(balls, [people] * len(balls), FPS)


def test_passer_keeps_possession_until_ball_is_received():
    out = possession([10.5] * 10 + list(np.linspace(11, 28, 20)) + [29.5] * 10)
    assert out[20].team == 0 and out[20].player is None
    assert out[-1].team == 1 and out[-1].player == B


def test_ball_flying_past_is_not_possession():
    out = possession([10.5] * 10 + [20, 29, 31, 40] + [50] * 5)
    assert {p.team for p in out} == {0}


def test_contested_ball_does_not_change_hands():
    out = possession([10.5] * 10 + [12.6] * 20, a=11.0, b=12.7)
    assert {p.team for p in out} == {0}


def test_possession_lapses_when_ball_is_lost():
    out = possession([10.5] * 10 + [None] * 100)
    assert out[30].team == 0 and out[-1].team == -1


def test_share_ignores_empty_frames():
    assert possession_share([0, 0, 0, 1, -1, -1]) == (75.0, 25.0)
    assert possession_share([-1]) == (50.0, 50.0)


def pixel(x, y):
    return tuple(project(camera(), np.array([[x, y]], float))[0])


def test_ignores_a_mark_on_the_grass():
    mark = (*pixel(60, 20), 0.8)
    # Play passes by with a weaker ball; without it, only the mark is ever seen.
    records = [record(balls=[mark, (*pixel(40 + 0.01 * i, 45), 0.5)] if i % 250 < 125 else [mark])
               for i in range(1500)]
    path = find_ball_path(records, FPS)
    found = [p for p in path if p is not None]
    assert len(found) >= 750
    assert all(abs(p.pitch[1] - 45) < 1 for p in found)


def test_keeps_a_real_ball_waiting_for_a_free_kick():
    records = [record(balls=[(*pixel(60, 20), 0.6)]) for _ in range(int(20 * FPS))]
    assert all(p is not None for p in find_ball_path(records, FPS))


def test_ignores_a_spare_ball_beside_the_pitch():
    records = [record(balls=[(*pixel(50, 69.8), 0.9)]) for _ in range(int(5 * FPS))]
    assert all(p is None for p in find_ball_path(records, FPS))


def test_finds_the_ball_again_far_away_after_a_long_gap():
    records = [record(balls=[(*pixel(35, 30), 0.7)] if i < 50 else
                      [(*pixel(75, 10), 0.7)] if i >= 150 else []) for i in range(200)]
    path = find_ball_path(records, FPS)
    assert path[10] is not None and path[190] is not None
    assert path[100] is None
