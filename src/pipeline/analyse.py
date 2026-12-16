"""Second pass: turn raw observations into players, a ball path and possession."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.analytics.possession_tracker import Positions, Possession, assign_possession
from src.pipeline.records import FrameRecord
from src.tracking.ball_path import BallPoint, find_ball_path
from src.tracking.identity import REFEREE, Player, build_players, kit_bgr


@dataclass
class MatchAnalysis:
    fps: float
    records: list[FrameRecord]
    players: list[Player]
    team_colours: list[tuple[int, int, int]]     # BGR
    ball: list[Optional[BallPoint]]
    positions: list[Positions]                   # footballers only, in metres
    possession: list[Possession]


def analyse(records: list[FrameRecord], fps: float) -> MatchAnalysis:
    players, kits = build_players(records, fps)
    ball = find_ball_path(records, fps)
    positions: list[Positions] = [{} for _ in records]
    for p in players:
        if p.role == REFEREE:
            continue
        for frame, row in p.detections.items():
            xy = records[frame].feet[row]
            if not np.isnan(xy).any():
                positions[frame][p.id] = (p.team, xy)
    possession = assign_possession([b.pitch if b else None for b in ball], positions, fps)
    return MatchAnalysis(fps, records, players, [kit_bgr(k) for k in kits],
                         ball, positions, possession)
