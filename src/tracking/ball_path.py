"""
Finds the single most plausible ball path through all candidate detections.

Instead of trusting the most confident detection in each frame, this searches for
the sequence that is both confident and physically possible. False detections need
an impossible jump to reach, so they are skipped. Short gaps are then filled
between the detections on either side.

Marks on the grass and spare balls beside the pitch look like a ball that never
moves, and need no jump at all. They are found and removed first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.pipeline.records import FrameRecord, foot_points
from src.pitch.mapper import project
from src.pitch.template import LENGTH, WIDTH

DETECTED, ESTIMATED = "detected", "estimated"

MAX_SPEED = 1100.0          # source pixels per second, with camera motion removed
SLACK = 12.0                # pixels of detection noise
MAX_SEARCH_SECONDS = 2.0    # after a longer gap the ball may reappear anywhere
MAX_FILL_SECONDS = 1.0      # longest gap that gets estimated positions
MISS_COST = 0.22            # price of each frame left without a detection
MOVE_COST = 0.5             # price of moving at top speed
# Balls in the air appear beyond the far touchline, never beyond the near one.
MARGIN_X, MARGIN_FAR, MARGIN_NEAR = 4.0, 25.0, 2.5

# A real ball rests in one place now and then. A mark is seen in the same place over
# and over, so it must turn up in many separate periods spread over a long time.
MARK_RADIUS = 0.6           # metres
MARK_PERIOD = 5.0           # seconds
MARK_MIN_SEEN = 0.4         # seconds of sightings for a period to count; passing balls are quicker
MARK_MIN_PERIODS = 6
MARK_MIN_SPAN = 45.0        # seconds between the first and last sighting
OFF_PITCH = 1.0             # metres outside the lines: a ball resting there is out of play
OFF_PITCH_SEEN = 3.0        # seconds of sightings, in total, that show it is resting
MARK_BLOCK = 180.0          # long videos are checked in blocks of about this many seconds


@dataclass
class BallPoint:
    image: np.ndarray                 # centre, source pixels
    pitch: np.ndarray                 # metres (assumes the ball is on the ground)
    status: str
    confidence: float = 0.0           # of the detection; 0 when estimated


def _candidates(rec: FrameRecord) -> np.ndarray:
    """Plausible candidates as (cx, cy, ground x, ground y, confidence)."""
    if rec.pitch_to_image is None or len(rec.balls) == 0:
        return np.empty((0, 5))
    centre = (rec.balls[:, :2] + rec.balls[:, 2:4]) / 2
    ground = project(np.linalg.inv(rec.pitch_to_image), foot_points(rec.balls[:, :4]))
    ok = (ground[:, 0] > -MARGIN_X) & (ground[:, 0] < LENGTH + MARGIN_X) \
        & (ground[:, 1] > -MARGIN_FAR) & (ground[:, 1] < WIDTH + MARGIN_NEAR)
    return np.c_[centre, ground, rec.balls[:, 4]][ok]


def _find_marks(frames: np.ndarray, ground: np.ndarray, fps: float) -> list[np.ndarray]:
    """Pitch positions where a "ball" keeps being seen. frames and ground: one row per candidate."""
    marks = []
    while len(frames) >= MARK_MIN_PERIODS:
        cells, count = np.unique(np.round(ground / MARK_RADIUS), axis=0, return_counts=True)
        if count.max() < MARK_MIN_PERIODS / 2:          # a spot can straddle two or more cells
            break
        spot = cells[count.argmax()] * MARK_RADIUS
        for _ in range(3):
            near = np.linalg.norm(ground - spot, axis=1) <= MARK_RADIUS
            if not near.any():
                break
            spot = np.median(ground[near], axis=0)
        seen = np.unique(frames[near]) / fps
        periods, times = np.unique(seen // MARK_PERIOD, return_counts=True)
        periods = periods[times >= MARK_MIN_SEEN * fps]
        x, y = spot
        outside = max(-x, x - LENGTH, -y, y - WIDTH) > OFF_PITCH
        if outside and len(seen) >= OFF_PITCH_SEEN * fps:
            marks.append(spot)
        elif len(periods) >= MARK_MIN_PERIODS and np.ptp(periods) * MARK_PERIOD >= MARK_MIN_SPAN:
            marks.append(spot)
        # Done with this spot; the cell itself goes too, so the loop always ends.
        near |= (np.round(ground / MARK_RADIUS) == cells[count.argmax()]).all(axis=1)
        frames, ground = frames[~near], ground[~near]
    return marks


def _remove_marks(candidates: list[np.ndarray], fps: float) -> list[np.ndarray]:
    blocks = max(1, round(len(candidates) / (MARK_BLOCK * fps)))
    kept = []
    for block in np.array_split(np.arange(len(candidates)), blocks):
        frames = np.concatenate([np.full(len(candidates[f]), f) for f in block])
        ground = np.vstack([candidates[f][:, 2:4] for f in block])
        marks = _find_marks(frames, ground, fps)
        for f in block:
            c = candidates[f]
            for mark in marks:
                c = c[np.linalg.norm(c[:, 2:4] - mark, axis=1) > MARK_RADIUS]
            kept.append(c)
    return kept


def _best_sequence(records, candidates, fps) -> dict[int, int]:
    """Dynamic programming over (frame, candidate). Returns frame -> candidate index."""
    reach = int(MAX_SEARCH_SECONDS * fps)
    score, back = {}, {}
    earlier = None          # best node too long ago to say where the ball has gone since
    for f, cands in enumerate(candidates):
        old = f - reach - 1
        if old >= 0:
            for c in range(len(candidates[old])):
                if earlier is None or score[old, c] > score[earlier]:
                    earlier = (old, c)
        for c, cand in enumerate(cands):
            gain = 0.35 + cand[4]
            best, prev = gain - MISS_COST * min(f, reach), None
            if earlier is not None and score[earlier] + gain - MISS_COST * reach > best:
                best, prev = score[earlier] + gain - MISS_COST * reach, earlier
            for g in range(max(0, f - reach), f):
                if len(candidates[g]) == 0:
                    continue
                # Where the earlier candidates would appear with today's camera.
                motion = records[f].pitch_to_image @ np.linalg.inv(records[g].pitch_to_image)
                moved = np.linalg.norm(project(motion, candidates[g][:, :2]) - cand[:2], axis=1)
                allowed = SLACK + MAX_SPEED * (f - g) / fps
                for b in np.flatnonzero(moved <= allowed):
                    s = score[g, b] + gain - MISS_COST * (f - g - 1) - MOVE_COST * moved[b] / allowed
                    if s > best:
                        best, prev = s, (g, int(b))
            score[f, c], back[f, c] = best, prev
    if not score:
        return {}
    last = len(candidates) - 1
    node = max(score, key=lambda k: score[k] - MISS_COST * min(last - k[0], reach))
    path = {}
    while node is not None:
        path[node[0]] = node[1]
        node = back[node]
    return path


def find_ball_path(records: list[FrameRecord], fps: float) -> list[Optional[BallPoint]]:
    candidates = _remove_marks([_candidates(r) for r in records], fps)
    path = _best_sequence(records, candidates, fps)
    points: list[Optional[BallPoint]] = [None] * len(records)
    for f, c in path.items():
        cand = candidates[f][c]
        points[f] = BallPoint(cand[:2], cand[2:4], DETECTED, float(cand[4]))

    frames = sorted(path)
    for a, b in zip(frames[:-1], frames[1:]):
        if not 1 < b - a <= MAX_FILL_SECONDS * fps:
            continue
        for f in range(a + 1, b):
            if records[f].pitch_to_image is None:
                continue
            t = (f - a) / (b - a)
            seen = []
            for end in (a, b):
                motion = records[f].pitch_to_image @ np.linalg.inv(records[end].pitch_to_image)
                seen.append(project(motion, points[end].image)[0])
            points[f] = BallPoint((1 - t) * seen[0] + t * seen[1],
                                  (1 - t) * points[a].pitch + t * points[b].pitch, ESTIMATED)
    return points
