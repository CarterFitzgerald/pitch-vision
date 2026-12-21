import numpy as np

from src.analytics.movement import MAX_SPEED, smooth_track, summarise
from tests.helpers import FPS


def runner(speeds, noise=0.1, seed=0):
    """A player running along x at the given speed each frame, seen with box jitter."""
    rng = np.random.default_rng(seed)
    x = np.cumsum(np.asarray(speeds, float) / FPS)
    xy = np.c_[x, np.full_like(x, 30.0)]
    return np.arange(len(x)), xy + rng.normal(0, noise, xy.shape), x[-1] - x[0]


def test_jitter_does_not_add_distance():
    frames, xy, true = runner([4.0] * 500)
    raw = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    moved = summarise(smooth_track(frames, xy, FPS), FPS)
    assert raw > 1.3 * true                     # what counting every wobble would give
    assert abs(moved.distance - true) < 0.03 * true
    assert abs(moved.top_speed - 4.0) < 0.5


def test_standing_still_is_not_running():
    frames, xy, _ = runner([0.0] * 500)
    moved = summarise(smooth_track(frames, xy, FPS), FPS)
    assert moved.distance < 0.1 * 500 / FPS     # under 0.1 m/s on average


def test_sprints_and_high_speed_running():
    speeds = [3.0] * 100 + [8.0] * 50 + [3.0] * 100 + [8.0] * 10 + [3.0] * 100
    frames, xy, _ = runner(speeds, noise=0.03)
    moved = summarise(smooth_track(frames, xy, FPS), FPS)
    assert moved.sprints == 1                   # the second burst is too short to count
    assert 7.5 < moved.top_speed < 8.5
    assert 0.25 * 60 * 8 / FPS < moved.high_speed_distance


def test_jump_to_another_person_is_left_out():
    frames, xy, _ = runner([4.0] * 300, noise=0.03)
    xy[150:] += [0.0, 15.0]                     # the box moves to someone 15 m away
    track = smooth_track(frames, xy, FPS)
    assert np.isnan(track.speed[150])
    assert np.nanmax(track.speed) <= MAX_SPEED
    assert abs(summarise(track, FPS).distance - 4.0 * 300 / FPS) < 0.15 * 4.0 * 300 / FPS


def test_gaps_and_unknown_positions():
    frames, xy, _ = runner([4.0] * 300, noise=0.03)
    frames = np.r_[frames[:100], frames[200:] + 50]     # out of view for a while
    xy = np.r_[xy[:100], xy[200:]]
    xy[5] = np.nan                                      # and once without a pitch mapping
    track = smooth_track(frames, xy, FPS)
    assert len(track.frames) == 199
    assert np.isnan(summarise(smooth_track(frames[:10], xy[:10], FPS), FPS).top_speed)
