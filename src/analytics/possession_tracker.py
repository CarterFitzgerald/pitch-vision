"""
Ball possession, measured in metres on the pitch.

A player controls the ball when they are the closest player to it, within reach,
for long enough to count as a touch. Their team then keeps possession, including
while a pass is travelling, until the other team takes control or the ball is lost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.pitch.template import LENGTH, WIDTH

REACH = 2.0                  # metres
KEEP_MARGIN = 0.7            # a challenger must be this much closer to take over
MIN_CONTROL_SECONDS = 0.2    # shorter spells are passes flying by, not control
MAX_LOST_SECONDS = 3.0       # possession lapses when the ball is unseen or off the pitch
ROLLING_SECONDS = 12.0

# player id -> (team, position in metres)
Positions = dict[int, tuple[int, np.ndarray]]


@dataclass
class Possession:
    team: int = -1                      # -1 = nobody
    player: Optional[int] = None        # set only while a player controls the ball


def _nearest_players(balls, positions) -> list[Optional[int]]:
    holder, out = None, []
    for ball, people in zip(balls, positions):
        if ball is None or not people:
            holder = None
            out.append(None)
            continue
        dist = {pid: float(np.linalg.norm(xy - ball)) for pid, (_, xy) in people.items()}
        best = min(dist, key=dist.get)
        if holder in dist and dist[holder] <= REACH and dist[holder] - dist[best] < KEEP_MARGIN:
            best = holder
        holder = best if dist[best] <= REACH else None
        out.append(holder)
    return out


def _drop_short_spells(holders, min_frames) -> list[Optional[int]]:
    out, start = list(holders), 0
    for i in range(1, len(holders) + 1):
        if i == len(holders) or holders[i] != holders[start]:
            if i - start < min_frames:
                out[start:i] = [None] * (i - start)
            start = i
    return out


def _takes_over(spell, team, balls, positions, min_frames) -> bool:
    """A team wins the ball only with clear control, not while both sides contest it."""
    clear = sum(
        not any(t != team and np.linalg.norm(xy - balls[i]) <= REACH
                for t, xy in positions[i].values())
        for i in spell)
    return clear >= min_frames


def _in_play(ball) -> bool:
    return ball is not None and -1 <= ball[0] <= LENGTH + 1 and ball[1] <= WIDTH + 1


def assign_possession(
    balls: list[Optional[np.ndarray]], positions: list[Positions], fps: float,
) -> list[Possession]:
    """balls: ball position in metres per frame, or None when unknown."""
    min_frames = max(1, round(MIN_CONTROL_SECONDS * fps))
    holders = _drop_short_spells(_nearest_players(balls, positions), min_frames)
    result, team, lost, i = [], -1, 0, 0
    while i < len(holders):
        j = i
        while j < len(holders) and holders[j] == holders[i]:
            j += 1
        if holders[i] is not None:
            new = positions[i][holders[i]][0]
            if team == -1 or new == team or _takes_over(range(i, j), new, balls, positions, min_frames):
                team = new
        for k in range(i, j):
            # A high ball can project beyond the far touchline, so only the other
            # three sides count as out of play.
            lost = 0 if _in_play(balls[k]) else lost + 1
            if lost > MAX_LOST_SECONDS * fps:
                team = -1
            mine = holders[k] is not None and positions[k][holders[k]][0] == team
            result.append(Possession(team, holders[k] if mine else None))
        i = j
    return result


def possession_share(teams: list[int]) -> tuple[float, float]:
    """Percentages for teams 0 and 1, ignoring frames with no possession."""
    a, b = teams.count(0), teams.count(1)
    return (50.0, 50.0) if a + b == 0 else (100 * a / (a + b), 100 * b / (a + b))
