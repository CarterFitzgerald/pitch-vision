"""
Finds the single most plausible ball path through all candidate detections.

Instead of trusting the most confident detection in each frame, this searches for
the sequence that is both confident and physically possible. False detections need
an impossible jump to reach, so they are skipped. Short gaps are then filled
between the detections on either side.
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
MAX_SEARCH_SECONDS = 2.0    # longest gap the path may jump over
MAX_FILL_SECONDS = 1.0      # longest gap that gets estimated positions
MISS_COST = 0.22            # price of each frame left without a detection
MOVE_COST = 0.5             # price of moving at top speed
# Balls in the air appear beyond the far touchline, never beyond the near one.
MARGIN_X, MARGIN_FAR, MARGIN_NEAR = 4.0, 25.0, 2.5


@dataclass
class BallPoint:
    image: np.ndarray                 # centre, source pixels
    pitch: np.ndarray                 # metres (assumes the ball is on the ground)
    status: str


def _candidates(rec: FrameRecord) -> np.ndarray:
    """Plausible candidates as (cx, cy, ground x, ground y, confidence)."""
    if rec.pitch_to_image is None or len(rec.balls) == 0:
        return np.empty((0, 5))
    centre = (rec.balls[:, :2] + rec.balls[:, 2:4]) / 2
    ground = project(np.linalg.inv(rec.pitch_to_image), foot_points(rec.balls[:, :4]))
    ok = (ground[:, 0] > -MARGIN_X) & (ground[:, 0] < LENGTH + MARGIN_X) \
        & (ground[:, 1] > -MARGIN_FAR) & (ground[:, 1] < WIDTH + MARGIN_NEAR)
    return np.c_[centre, ground, rec.balls[:, 4]][ok]


def _best_sequence(records, candidates, fps) -> dict[int, int]:
    """Dynamic programming over (frame, candidate). Returns frame -> candidate index."""
    reach = int(MAX_SEARCH_SECONDS * fps)
    score, back = {}, {}
    for f, cands in enumerate(candidates):
        for c, cand in enumerate(cands):
            gain = 0.35 + cand[4]
            best, prev = gain - MISS_COST * min(f, reach), None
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
    candidates = [_candidates(r) for r in records]
    path = _best_sequence(records, candidates, fps)
    points: list[Optional[BallPoint]] = [None] * len(records)
    for f, c in path.items():
        cand = candidates[f][c]
        points[f] = BallPoint(cand[:2], cand[2:4], DETECTED)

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
