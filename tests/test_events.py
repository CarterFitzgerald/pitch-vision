import numpy as np

from src.analytics.events import (CROSS, FINAL_THIRD, INTERCEPTION, PASS, TACKLE, THROW_IN,
                                  attacking, find_events, team_stats)
from src.analytics.possession_tracker import assign_possession
from src.analytics.touches import find_jumps, find_touches
from src.pipeline.analyse import analyse
from src.pitch.mapper import project
from src.render.pass_map import draw_pass_map
from tests.helpers import FPS, GREEN_KIT, WHITE_KIT, camera, record


def path(*points):
    """Ball positions from (frame, x, y) corners, straight lines in between."""
    f, x, y = zip(*points)
    frames = np.arange(f[-1] + 1)
    return [np.array(p) for p in zip(np.interp(frames, f, x), np.interp(frames, f, y))]


def events(balls, people, seen=True, jumped=None):
    """people: id -> (team, x, y), standing still."""
    positions = [{k: (t, np.array([x, y], float)) for k, (t, x, y) in people.items()}
                 for _ in balls]
    possession = assign_possession(balls, positions, FPS)
    return find_events(balls, positions, possession, [], np.full(len(balls), 0.8 if seen else 0.0),
                       np.zeros(len(balls), bool) if jumped is None else jumped, FPS)


def of(found, kind):
    return [e for e in found if e.type == kind]


def test_completed_pass():
    found = events(path((0, 40, 30), (25, 40, 30), (50, 55, 30), (80, 55, 30)),
                   {1: (0, 40, 30), 2: (0, 55, 30), 3: (1, 48, 45)})
    (p,) = of(found, PASS)
    assert (p.team, p.player, p.receiver, p.complete) == (0, 1, 2, True)
    assert 25 <= p.frame <= 30 and 45 <= p.end_frame <= 52
    assert p.progressive and not of(found, INTERCEPTION)


def test_progressive_depends_on_direction():
    ball = path((0, 40, 30), (25, 40, 30), (50, 55, 30), (80, 55, 30))
    (p,) = of(events(ball, {1: (1, 40, 30), 2: (1, 55, 30)}), PASS)
    assert p.complete and not p.progressive         # team 1 attacks the other way


def test_interception_is_a_failed_pass():
    found = events(path((0, 40, 30), (25, 40, 30), (50, 55, 30), (80, 55, 30)),
                   {1: (0, 40, 30), 2: (1, 55, 30)})
    (p,), (i,) = of(found, PASS), of(found, INTERCEPTION)
    assert p.team == 0 and not p.complete
    assert i.team == 1 and i.player == 2


def test_losing_the_ball_at_close_range_is_a_tackle():
    found = events(path((0, 40, 30), (25, 40, 30), (30, 43, 30), (60, 43, 30)),
                   {1: (0, 40, 30), 2: (1, 43.5, 30)})
    assert not of(found, PASS) and len(of(found, TACKLE)) == 1


def test_ball_kicked_out_is_a_failed_pass():
    found = events(path((0, 60, 50), (25, 60, 50), (50, 62, 72), (80, 62, 73)),
                   {1: (0, 60, 50), 2: (0, 40, 20)})
    (p,) = of(found, PASS)
    assert not p.complete and p.receiver is None


def test_unseen_or_impossible_balls_make_no_passes():
    ball = path((0, 40, 30), (25, 40, 30), (50, 55, 30), (80, 55, 30))
    people = {1: (0, 40, 30), 2: (0, 55, 30)}
    assert not of(events(ball, people, seen=False), PASS)
    jumped = np.zeros(len(ball), bool)
    jumped[35] = True
    assert not of(events(ball, people, jumped=jumped), PASS)


def test_ball_rolling_past_a_player_is_one_pass():
    found = events(path((0, 40, 30), (25, 40, 30), (55, 58, 30), (85, 58, 30)),
                   {1: (0, 40, 30), 2: (0, 49, 31.2), 3: (0, 58, 30)})
    (p,) = of(found, PASS)
    assert (p.player, p.receiver) == (1, 3)


def test_final_third_entry_and_corridor():
    # Team 0 attacks right, so low y (the far side) is its left.
    ball = path((0, 60, 10), (25, 60, 10), (50, 78, 10), (80, 78, 10))
    (e,) = of(events(ball, {1: (0, 60, 10), 2: (0, 78, 10)}), FINAL_THIRD)
    assert (e.team, e.corridor, e.method, e.player, e.receiver) == (0, "left", "pass", 1, 2)
    # The same place on the pitch is on team 1's right, in its attacking third at the other end.
    ball = path((0, 45, 10), (25, 45, 10), (50, 27, 10), (80, 27, 10))
    (e,) = of(events(ball, {1: (1, 45, 10), 2: (1, 27, 10)}), FINAL_THIRD)
    assert (e.team, e.corridor) == (1, "right")


def test_winning_the_ball_in_the_final_third_is_not_an_entry():
    ball = path((0, 90, 30), (25, 90, 30), (45, 80, 30), (80, 80, 30))
    assert not of(events(ball, {1: (1, 90, 30), 2: (0, 80, 30)}), FINAL_THIRD)


def test_goalmouth_scramble_is_not_a_pass():
    ball = path((0, 95, 30), (25, 95, 30), (45, 101, 30), (70, 101, 30))
    people = {1: (0, 95, 30), 2: (0, 101, 30)}
    assert len(of(events(ball, people), PASS)) == 1
    people |= {k: (k % 2, 95.5 + 0.5 * k, 34.5) for k in range(3, 9)}
    assert not of(events(ball, people), PASS)


def test_crosses_and_throw_ins_are_not_passes():
    ball = path((0, 90, 5), (25, 90, 5), (50, 96, 30), (80, 96, 30))
    found = events(ball, {1: (0, 90, 5), 2: (0, 96, 30)})
    assert len(of(found, CROSS)) == 1 and not of(found, PASS)
    ball = path((0, 50, 67.5), (25, 50, 67.5), (50, 55, 55), (80, 55, 55))
    found = events(ball, {1: (0, 50, 68.6), 2: (0, 55, 55)})
    assert len(of(found, THROW_IN)) == 1 and not of(found, PASS)


def test_attacking_flips_only_the_right_hand_team():
    assert attacking([10, 5], 0).tolist() == [10, 5]
    assert attacking([10, 5], 1).tolist() == [95, 63]


def scene(ball_at):
    """Ten players standing still, with the ball at pitch position ball_at(frame)."""
    people = [(k, WHITE_KIT, (40 + 6 * k, 10 + 10 * k)) for k in range(5)]
    people += [(k + 5, GREEN_KIT, (45 + 6 * k, 5 + 10 * k)) for k in range(5)]
    return [record(people, [(*project(camera(), np.array([ball_at(i)], float))[0], 0.9)])
            for i in range(100)]


def test_first_time_pass_is_a_touch():
    # Into player 2 at (52, 30) and straight back out the other way.
    a = analyse(scene(lambda i: (52 + 0.5 * abs(i - 50), 30)), FPS)
    touches = find_touches(a.records, a.players, a.ball, FPS)
    assert any(abs(t.frame - 50) <= 3 for t in touches)
    assert not find_jumps(a.records, a.ball, FPS).any()


def test_pass_map_and_team_stats():
    def ball(i):
        return (40, 10.5) if i < 30 else (46, 20.5) if i > 50 else (40 + 0.3 * (i - 30), 10.5 + 0.5 * (i - 30))
    a = analyse(scene(ball), FPS)
    stats = [team_stats(a.events, t) for t in (0, 1)]
    assert sum(s.attempted for s in stats) == 1 and sum(s.completed for s in stats) == 1
    drawn = draw_pass_map(a)
    a.events = []
    assert (drawn != draw_pass_map(a)).any()
    assert team_stats([], 0).accuracy is None
