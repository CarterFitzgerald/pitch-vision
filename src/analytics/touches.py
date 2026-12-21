"""
Finds quick touches: first-time passes, headers and clearances.

These are too short to count as control, and a headed ball isn't at anyone's feet.
What gives them away is the ball changing course sharply while it overlaps a player.
The camera only turns and zooms, so moving nearby frames into the current one with the
pitch mapping removes its motion, for balls in the air as well as on the ground.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.pipeline.records import FrameRecord
from src.pitch.mapper import project
from src.tracking.ball_path import BallPoint
from src.tracking.identity import REFEREE, Player

PLAYER_HEIGHT = 1.8         # metres, turns pixels at a player into metres
STEP_SECONDS = 0.16         # the ball's velocity is measured over this long
MIN_CHANGE = 10.0           # m/s change in velocity
MIN_TURN = 35.0             # degrees, unless the ball sets off from slow or nearly stops
SLOW = 4.0                  # m/s
MAX_BALL_SPEED = 38.0       # m/s; faster is the ball path jumping to another object
MIN_GAP_SECONDS = 0.3       # between touches
JUMP_SPEED = 45.0           # m/s; no ball in play moves this fast
JUMP_SECONDS = 0.2          # time over which that speed is measured


@dataclass
class Touch:
    frame: int
    player: int
    team: int


def _player_at(ball: np.ndarray, frame: int, players, rec: FrameRecord):
    """The player whose body the ball overlaps, and their height in pixels."""
    best, found = np.inf, None
    for p in players:
        x0, y0, x1, y1 = rec.boxes[p.detections[frame]]
        h = y1 - y0
        if (x0 - 0.25 * h <= ball[0] <= x1 + 0.25 * h
                and y0 - 0.25 * h <= ball[1] <= y1 + 0.15 * h):
            away = abs(ball[0] - (x0 + x1) / 2) / h
            if away < best:
                best, found = away, (p, h)
    return found


def _is_kick(v_in: np.ndarray, v_out: np.ndarray) -> bool:
    before, after = np.linalg.norm(v_in), np.linalg.norm(v_out)
    if max(before, after) > MAX_BALL_SPEED or np.linalg.norm(v_out - v_in) < MIN_CHANGE:
        return False
    if min(before, after) < SLOW:
        return True
    turn = np.degrees(np.arccos(np.clip(v_in @ v_out / (before * after), -1, 1)))
    return bool(turn >= MIN_TURN)


def find_touches(records: list[FrameRecord], players: list[Player],
                 ball: list[Optional[BallPoint]], fps: float) -> list[Touch]:
    k = max(2, round(STEP_SECONDS * fps))
    present: list[list[Player]] = [[] for _ in records]
    for p in players:
        if p.role != REFEREE:
            for f in p.detections:
                present[f].append(p)

    found: list[tuple[float, Touch]] = []
    for i in range(k, len(records) - k):
        near = (i - k, i, i + k)
        if any(ball[j] is None or records[j].pitch_to_image is None for j in near):
            continue
        hit = _player_at(ball[i].image, i, present[i], records[i])
        if hit is None:
            continue
        player, height = hit
        here = records[i].pitch_to_image
        before, now, after = (
            project(here @ np.linalg.inv(records[j].pitch_to_image), ball[j].image[None])[0]
            for j in near)
        to_speed = PLAYER_HEIGHT / height * fps / k
        v_in, v_out = (now - before) * to_speed, (after - now) * to_speed
        if _is_kick(v_in, v_out):
            found.append((float(np.linalg.norm(v_out - v_in)), Touch(i, player.id, player.team)))

    # Keep the sharpest change of each group.
    kept: list[Touch] = []
    for _, t in sorted(found, key=lambda f: -f[0]):
        if all(abs(t.frame - other.frame) > MIN_GAP_SECONDS * fps for other in kept):
            kept.append(t)
    return sorted(kept, key=lambda t: t.frame)


def find_jumps(records: list[FrameRecord], ball: list[Optional[BallPoint]], fps: float) -> np.ndarray:
    """Frames from which the ball path moves impossibly fast, so it is following something
    else before or after. Measured in the picture, because a high ball appears to race
    across the pitch map."""
    known = [i for i, b in enumerate(ball) if b is not None and records[i].pitch_to_image is not None]
    window = max(1, round(JUMP_SECONDS * fps))
    jumps = np.zeros(len(ball), bool)
    for n, i in enumerate(known):
        j = known[min(n + window, len(known) - 1)]
        if j == i or not len(records[i].boxes):
            continue
        moved = project(records[i].pitch_to_image @ np.linalg.inv(records[j].pitch_to_image),
                        ball[j].image[None])[0] - ball[i].image
        height = np.median(records[i].boxes[:, 3] - records[i].boxes[:, 1])
        speed = np.linalg.norm(moved) * PLAYER_HEIGHT / height * fps / max(j - i, window)
        jumps[i] = speed > JUMP_SPEED
    return jumps
