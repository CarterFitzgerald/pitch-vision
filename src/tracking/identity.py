"""
Turns raw tracks into stable players, each with a role and a team.

Works on the whole clip at once, so every decision uses all of a player's frames:
  1. Find the two most common shirt colours.
  2. Split tracks whose colour changes midway (the tracker swapped two players).
  3. Rejoin pieces that end and restart nearby on the pitch.
  4. Give each player one role and one team. Goalkeepers wear neither team's
     colour, so they get the team that defends their end.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment

from src.pitch.template import LENGTH
from src.pipeline.records import CLASS_GOALKEEPER, CLASS_REFEREE, FrameRecord

PLAYER, GOALKEEPER, REFEREE = "player", "goalkeeper", "referee"

KIT_DISTANCE = 45.0        # Lab distance beyond which a shirt belongs to neither team
KIT_SPREAD = 30.0          # Lab variation expected within one kit
SPLIT_SECONDS = 0.6        # a colour change must last this long to split a track
MAX_GAP_SECONDS = 3.0      # longest disappearance that can be rejoined
MAX_OVERLAP_SECONDS = 1.0  # the tracker may briefly follow one player twice
MAX_RUN_SPEED = 8.0        # m/s
MIN_FRAMES = 12            # shorter leftovers are treated as noise
KEEPER_RANGE = 35.0        # metres from goal line


@dataclass
class Player:
    id: int
    role: str
    team: int                                   # 0, 1, or -1 for referees
    confidence: float                           # share of frames whose shirt agrees
    detections: dict[int, int] = field(default_factory=dict)   # frame -> row in record


@dataclass
class _Piece:
    frames: np.ndarray
    rows: np.ndarray
    colours: np.ndarray
    feet: np.ndarray
    classes: np.ndarray

    def part(self, mask) -> "_Piece":
        return _Piece(self.frames[mask], self.rows[mask], self.colours[mask],
                      self.feet[mask], self.classes[mask])

    @staticmethod
    def join(pieces: list["_Piece"]) -> "_Piece":
        joined = _Piece(*(np.concatenate([getattr(p, f) for p in pieces]) for f in
                          ("frames", "rows", "colours", "feet", "classes")))
        _, first = np.unique(joined.frames, return_index=True)
        return joined.part(first)


def _raw_tracks(records: list[FrameRecord]) -> list[_Piece]:
    rows: dict[int, list] = {}
    for f, rec in enumerate(records):
        for row, tid in enumerate(rec.track_ids):
            if tid >= 0:
                rows.setdefault(int(tid), []).append((f, row))
    pieces = []
    for items in rows.values():
        pieces.append(_Piece(
            np.array([f for f, _ in items]), np.array([r for _, r in items]),
            np.array([records[f].colours[r] for f, r in items]),
            np.array([records[f].feet[r] for f, r in items]),
            np.array([records[f].classes[r] for f, r in items])))
    return pieces


def _median(values: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(values).any(axis=1)
    return np.median(values[ok], axis=0) if ok.any() else np.full(values.shape[1], np.nan)


def learn_kits(pieces: list[_Piece], fps: float) -> np.ndarray:
    """Lab colours of the two outfield kits, shape (2, 3)."""
    colours, weights = [], []
    for p in pieces:
        if np.mean(p.classes == CLASS_REFEREE) >= 0.5:
            continue
        # One-second chunks, so a track that swaps players doesn't blend two kits.
        for start in range(0, len(p.frames), round(fps)):
            chunk = p.colours[start:start + round(fps)]
            c = _median(chunk)
            if not np.isnan(c).any():
                colours.append(c)
                weights.append(len(chunk))
    colours, weights = np.array(colours), np.array(weights, float)
    if len(colours) < 4:
        raise ValueError("Not enough tracked players to tell the teams apart")
    # The kits are the two most worn colours. Clustering into two groups would be
    # fragile: one goalkeeper in black can pull both teams into a single cluster.
    near = np.linalg.norm(colours[:, None] - colours[None], axis=2) < KIT_SPREAD
    kits, free = [], np.ones(len(colours), bool)
    for _ in range(2):
        if not free.any():
            raise ValueError("Could not find two different kits")
        worn = np.where(free, (near & free) @ weights, -1.0)
        members = near[int(np.argmax(worn))] & free
        kit = np.median(colours[members], axis=0)
        kits.append(kit)
        free &= np.linalg.norm(colours - kit, axis=1) >= KIT_SPREAD
    return np.array(kits)


def _split_on_colour(piece: _Piece, kits: np.ndarray, fps: float) -> list[_Piece]:
    d = np.linalg.norm(piece.colours[:, None] - kits[None], axis=2)
    label = np.where(np.isnan(d[:, 0]), 0.5, (d[:, 1] < d[:, 0]).astype(float))
    if _is_other_kit(piece, kits):
        return [piece]
    window = 2 * int(SPLIT_SECONDS * fps) + 1
    smooth = median_filter(label, size=min(window, len(label) | 1), mode="nearest") > 0.5
    cuts = np.flatnonzero(np.diff(smooth.astype(int))) + 1
    return [piece.part(idx) for idx in np.split(np.arange(len(label)), cuts) if len(idx)]


def _is_other_kit(piece: _Piece, kits: np.ndarray) -> bool:
    c = _median(piece.colours)
    return not np.isnan(c).any() and np.linalg.norm(kits - c, axis=1).min() > KIT_DISTANCE


def _group(piece: _Piece, kits: np.ndarray) -> int:
    """0/1 = wears that kit, 2 = referee, 3 = wears neither kit (goalkeeper)."""
    if np.mean(piece.classes == CLASS_REFEREE) > 0.5:
        return 2
    if np.mean(piece.classes == CLASS_GOALKEEPER) > 0.5 or _is_other_kit(piece, kits):
        return 3
    c = _median(piece.colours)
    return -1 if np.isnan(c).any() else int(np.argmin(np.linalg.norm(kits - c, axis=1)))


def _velocity(piece: _Piece, at_end: bool, fps: float) -> np.ndarray:
    part = slice(-10, None) if at_end else slice(0, 10)
    f, xy = piece.frames[part], piece.feet[part]
    if len(f) < 5 or np.isnan(xy).any():
        return np.zeros(2)
    v = (xy[-1] - xy[0]) / ((f[-1] - f[0]) / fps)
    return v * min(1.0, MAX_RUN_SPEED / max(np.linalg.norm(v), 1e-6))


def _overlap_distance(a: _Piece, b: _Piece) -> float:
    """Typical distance between two pieces in the frames just around their overlap."""
    frames = np.arange(b.frames[0] - 2, a.frames[-1] + 3)
    where = [np.c_[[np.interp(frames, p.frames, p.feet[:, k]) for k in (0, 1)]].T for p in (a, b)]
    gap = np.linalg.norm(where[0] - where[1], axis=1)
    return float(np.min(gap)) if not np.isnan(gap).any() else np.inf


def _join_pieces(pieces: list[_Piece], groups: list[int], fps: float) -> list[list[int]]:
    n = len(pieces)
    none = 1e6
    cost = np.full((n, n), none)
    for i, a in enumerate(pieces):
        for j, b in enumerate(pieces):
            gap = b.frames[0] - a.frames[-1]
            if i == j or groups[i] != groups[j] or a.frames[0] >= b.frames[0] \
                    or a.frames[-1] >= b.frames[-1] \
                    or not -MAX_OVERLAP_SECONDS * fps <= gap <= MAX_GAP_SECONDS * fps:
                continue
            if gap <= 0:
                miss = _overlap_distance(a, b)
                if miss <= 2.5:
                    cost[i, j] = miss
                continue
            t = gap / fps
            end, start = a.feet[-1], b.feet[0]
            if np.isnan(end).any() or np.isnan(start).any():
                continue
            # Players rarely keep full speed through a gap, so damp the prediction.
            mid = (_velocity(a, True, fps) + _velocity(b, False, fps)) / 2
            miss = np.linalg.norm(end + mid * min(t, 1.0) - start)
            if miss <= 2.0 + 0.5 * MAX_RUN_SPEED * t:
                cost[i, j] = miss + 2.0 * t
    rows, cols = linear_sum_assignment(cost)
    following = {i: j for i, j in zip(rows, cols) if cost[i, j] < none}
    starts = set(range(n)) - set(following.values())
    chains = []
    for i in sorted(starts):
        chain = [i]
        while chain[-1] in following:
            chain.append(following[chain[-1]])
        chains.append(chain)
    return chains


def _absorb_fragments(merged: list[tuple[_Piece, int]]) -> list[tuple[_Piece, int]]:
    """Return short fragments to the longer player whose gap they fill."""
    merged = sorted(merged, key=lambda m: -len(m[0].frames))
    kept: list[tuple[_Piece, int]] = []
    for piece, group in merged:
        a, b = piece.frames[0], piece.frames[-1]
        for k, (whole, g) in enumerate(kept):
            inside = (whole.frames >= a) & (whole.frames <= b)
            before, after = whole.frames < a, whole.frames > b
            if g != group or inside.sum() > 0.5 * len(piece.frames) \
                    or not before.any() or not after.any():
                continue
            ends = np.r_[whole.feet[before][-1] - piece.feet[0], whole.feet[after][0] - piece.feet[-1]]
            if np.abs(ends).max() <= 2.5:
                kept[k] = (_Piece.join([whole, piece]), g)
                break
        else:
            kept.append((piece, group))
    return kept


def build_players(records: list[FrameRecord], fps: float) -> tuple[list[Player], np.ndarray]:
    """Returns players and the two kit colours in Lab. Team 0 defends the left goal."""
    raw = _raw_tracks(records)
    kits = learn_kits(raw, fps)
    pieces = [p for track in raw for p in _split_on_colour(track, kits, fps)]
    pieces = [p for p in pieces if len(p.frames) >= 3]
    groups = [_group(p, kits) for p in pieces]
    merged = [(_Piece.join([pieces[i] for i in chain]), groups[chain[0]])
              for chain in _join_pieces(pieces, groups, fps)]
    merged = [(p, g) for p, g in _absorb_fragments(merged) if len(p.frames) >= MIN_FRAMES and g != -1]

    # The team sitting further left, on average, defends the left goal.
    depth = [np.nanmedian(np.concatenate([p.feet[:, 0] for p, g in merged if g == k] or [[np.nan]]))
             for k in (0, 1)]
    if depth[1] < depth[0]:
        kits = kits[::-1]
        merged = [(p, {0: 1, 1: 0}.get(g, g)) for p, g in merged]

    players = []
    for number, (p, g) in enumerate(sorted(merged, key=lambda m: m[0].frames[0]), start=1):
        role, team, confidence = PLAYER, g, 1.0
        if g == 2:
            role, team = REFEREE, -1
        elif g == 3:
            x = np.nanmedian(p.feet[:, 0])
            if min(x, LENGTH - x) < KEEPER_RANGE:
                role, team = GOALKEEPER, int(x > LENGTH / 2)
            else:
                role, team = REFEREE, -1
        else:
            c = p.colours[~np.isnan(p.colours).any(axis=1)]
            d = np.linalg.norm(c[:, None] - kits[None], axis=2)
            confidence = float(np.mean(d.argmin(axis=1) == g)) if len(c) else 0.0
        players.append(Player(number, role, team, confidence,
                              dict(zip(p.frames.tolist(), p.rows.tolist()))))
    return players, kits


def kit_bgr(lab: np.ndarray) -> tuple[int, int, int]:
    pixel = np.uint8([[np.clip(lab, 0, 255)]])
    return tuple(int(v) for v in cv2.cvtColor(pixel, cv2.COLOR_LAB2BGR)[0, 0])
