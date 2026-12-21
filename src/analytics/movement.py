"""
Smoothed positions, speed and distance for every tracked person.

Positions jump by tens of centimetres from frame to frame because the feet are taken
from the bottom of a detection box. Counted directly, that noise adds over half again
to the distance run, so positions are smoothed over about a second first.

Anything faster than a person can run is a tracking error (a box that briefly
covers someone else, or a mapping slip), and those moments are left out of the
figures rather than counted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from src.pipeline.records import FrameRecord
from src.tracking.identity import Player

OUTLIER_SECONDS = 0.3       # a rolling median this long removes one-frame jumps
SMOOTH_SECONDS = 1.0
MAX_SPEED = 10.5            # m/s; the fastest footballers reach about 10
ERROR_MARGIN_SECONDS = 0.5  # also left out either side of an impossible speed
HIGH_SPEED = 5.5            # m/s (19.8 km/h), the usual threshold in match reports
SPRINT_SPEED = 7.0          # m/s (25.2 km/h)
MIN_SPRINT_SECONDS = 1.0


@dataclass
class Track:
    """One person's path. Rows match frames; speed is NaN where it isn't trusted."""
    frames: np.ndarray          # (n,) frame indices
    xy: np.ndarray              # (n, 2) metres, smoothed
    speed: np.ndarray           # (n,) m/s


@dataclass
class Movement:
    seconds: float              # time tracked with a trusted speed
    distance: float             # metres
    high_speed_distance: float  # metres covered above HIGH_SPEED
    top_speed: float            # m/s, NaN if never measured
    sprints: int


def _runs(frames: np.ndarray) -> list[np.ndarray]:
    """Row indices of each unbroken stretch of consecutive frames."""
    return np.split(np.arange(len(frames)), np.flatnonzero(np.diff(frames) > 1) + 1)


def smooth_track(frames: np.ndarray, xy: np.ndarray, fps: float) -> Track:
    """frames: sorted frame indices; xy: raw positions in metres, NaN when unknown."""
    known = ~np.isnan(xy).any(axis=1)
    frames, xy = frames[known], xy[known]
    smooth = np.full_like(xy, np.nan)
    speed = np.full(len(frames), np.nan)
    window = int(SMOOTH_SECONDS * fps) | 1
    margin = int(ERROR_MARGIN_SECONDS * fps)
    for run in _runs(frames):
        if len(run) <= window:
            continue                        # too short to tell running from noise
        steady = median_filter(xy[run], size=(int(OUTLIER_SECONDS * fps) | 1, 1), mode="nearest")
        smooth[run] = savgol_filter(steady, window, 2, axis=0)
        v = np.linalg.norm(savgol_filter(steady, window, 2, deriv=1, axis=0), axis=1) * fps
        bad = np.flatnonzero(v > MAX_SPEED)
        for b in bad:
            v[max(0, b - margin):b + margin + 1] = np.nan
        speed[run] = v
    return Track(frames, smooth, speed)


def summarise(track: Track, fps: float) -> Movement:
    ok = ~np.isnan(track.speed)
    step = track.speed[ok] / fps                    # metres covered in each frame
    fast = track.speed[ok] >= SPRINT_SPEED
    starts = np.flatnonzero(np.diff(np.r_[0, fast.astype(int), 0]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[0, fast.astype(int), 0]) == -1)
    sprints = int(np.sum(ends - starts >= MIN_SPRINT_SECONDS * fps))
    return Movement(
        seconds=float(ok.sum() / fps),
        distance=float(step.sum()),
        high_speed_distance=float(step[track.speed[ok] >= HIGH_SPEED].sum()),
        top_speed=float(track.speed[ok].max()) if ok.any() else float("nan"),
        sprints=sprints,
    )


def track_people(players: list[Player], records: list[FrameRecord], fps: float) -> dict[int, Track]:
    """Player id -> smoothed track, for everyone including referees."""
    tracks = {}
    for p in players:
        frames = np.array(sorted(p.detections))
        xy = np.array([records[f].feet[p.detections[f]] for f in frames]).reshape(-1, 2)
        tracks[p.id] = smooth_track(frames, xy, fps)
    return tracks
