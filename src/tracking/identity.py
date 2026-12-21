"""
Turns raw tracks into stable players, each with a role and a team.

Works on the whole clip at once, so every decision uses all of a player's frames:
  1. Find the two team kits, then any other shirts (goalkeepers, referees).
  2. Split tracks whose colour changes midway (the tracker swapped two people).
  3. Decide who in another shirt is a goalkeeper: they stay near the middle of one
     goal, and the detector doesn't see a referee.
  4. Rejoin pieces that end and restart nearby on the pitch.
  5. Give each player one role and one team. Goalkeepers get the team that defends
     their end.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import linear_sum_assignment

from src.pitch.template import LENGTH, WIDTH
from src.pipeline.records import CLASS_GOALKEEPER, CLASS_REFEREE, FrameRecord

PLAYER, GOALKEEPER, REFEREE = "player", "goalkeeper", "referee"

# Shadows and white shirt numbers mostly change brightness, so it counts for half.
LAB_WEIGHTS = np.array([0.5, 1.0, 1.0])
KIT_DISTANCE = 35.0        # weighted Lab distance beyond which a shirt is neither team's
KIT_SAMPLES = 400          # colour samples compared when learning the kits
SPLIT_SECONDS = 0.6        # a colour change must last this long to split a track
MAX_GAP_SECONDS = 3.0      # longest disappearance that can be rejoined
MAX_OVERLAP_SECONDS = 1.0  # the tracker may briefly follow one player twice
MAX_RUN_SPEED = 8.0        # m/s
MIN_FRAMES = 12            # shorter leftovers are treated as noise
OTHER_KIT_SECONDS = 3.0    # an extra shirt colour must be seen this long to count as a kit
MAX_OTHER_KITS = 4         # two goalkeepers and up to two sets of officials
KEEPER_RANGE = 25.0        # metres from the goal line
KEEPER_WIDTH = 20.0        # metres either side of the middle of the goal
REFEREE_SHARE = 0.1        # the detector often misses referees but rarely invents them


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


def _colour_distance(colours: np.ndarray, kits: np.ndarray) -> np.ndarray:
    """Distance from every colour (n, 3) to every kit (k, 3), shape (n, k)."""
    return np.linalg.norm((colours[:, None] - kits[None]) * LAB_WEIGHTS, axis=2)


def _colour_samples(pieces: list[_Piece], fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Typical colour of each second of each track, and its number of frames."""
    colours, weights = [], []
    for p in pieces:
        # One-second chunks, so a track that swaps players doesn't blend two kits.
        for start in range(0, len(p.frames), round(fps)):
            chunk = p.colours[start:start + round(fps)]
            c = _median(chunk)
            if not np.isnan(c).any():
                colours.append(c)
                weights.append(len(chunk))
    return np.array(colours).reshape(-1, 3), np.array(weights, float)


def learn_kits(pieces: list[_Piece], fps: float) -> np.ndarray:
    """Lab colours of the two outfield kits, shape (2, 3)."""
    colours, weights = _colour_samples(
        [p for p in pieces if np.mean(p.classes == CLASS_REFEREE) < 0.5], fps)
    if len(colours) < 4:
        raise ValueError("Not enough tracked players to tell the teams apart")
    if len(colours) > KIT_SAMPLES:
        pick = np.linspace(0, len(colours) - 1, KIT_SAMPLES).astype(int)
        colours, weights = colours[pick], weights[pick]
    # Find the pair of colours that best explains every shirt. The cost of a shirt that
    # fits neither is capped, so keepers and referees can't pull a kit towards them.
    cost = np.minimum(_colour_distance(colours, colours), KIT_DISTANCE)
    pair_cost = np.array([np.minimum(cost, cost[i]) @ weights for i in range(len(colours))])
    pair = np.unravel_index(np.argmin(pair_cost), pair_cost.shape)
    d = _colour_distance(colours, colours[list(pair)])
    own, fits = d.argmin(axis=1), d.min(axis=1) < KIT_DISTANCE
    if len(set(own[fits])) < 2:
        raise ValueError("Could not find two different kits")
    return np.array([np.median(colours[fits & (own == k)], axis=0) for k in (0, 1)])


def _learn_other_kits(pieces: list[_Piece], kits: np.ndarray, fps: float) -> np.ndarray:
    """Shirts that belong to neither team, most worn first, shape (k, 3)."""
    colours, weights = _colour_samples(pieces, fps)
    found: list[np.ndarray] = []
    while len(found) < MAX_OTHER_KITS:
        known = np.array([*kits, *found])
        free = _colour_distance(colours, known).min(axis=1) > KIT_DISTANCE
        colours, weights = colours[free], weights[free]
        if len(colours) == 0:
            break
        near = _colour_distance(colours, colours) < KIT_DISTANCE / 2
        worn = near @ weights
        best = int(np.argmax(worn))
        if worn[best] < OTHER_KIT_SECONDS * fps:
            break
        found.append(np.median(colours[near[best]], axis=0))
    return np.array(found).reshape(-1, 3)


def _split_on_colour(piece: _Piece, shirts: np.ndarray, fps: float) -> list[_Piece]:
    """Cut wherever the closest known shirt changes and stays changed."""
    known = ~np.isnan(piece.colours).any(axis=1)
    if not known.any():
        return [piece]
    nearest = _colour_distance(piece.colours[known], shirts).argmin(axis=1)
    window = 2 * int(SPLIT_SECONDS * fps) + 1
    # Votes for each shirt in a sliding window; frames without a colour don't vote.
    votes = np.zeros((len(piece.frames), len(shirts)))
    votes[np.flatnonzero(known), nearest] = 1
    label = uniform_filter1d(votes, window, axis=0, mode="nearest").argmax(axis=1)
    cuts = np.flatnonzero(np.diff(label)) + 1
    return [piece.part(idx) for idx in np.split(np.arange(len(label)), cuts) if len(idx)]


def _referee_share(piece: _Piece) -> float:
    return float(np.mean(piece.classes == CLASS_REFEREE))


def _in_goal_area(piece: _Piece) -> bool:
    if np.isnan(piece.feet).all():
        return False
    x, y = np.nanmedian(piece.feet, axis=0)
    return min(x, LENGTH - x) < KEEPER_RANGE and abs(y - WIDTH / 2) < KEEPER_WIDTH


def _groups(pieces: list[_Piece], shirts: np.ndarray) -> list[int]:
    """
    Per piece: 0/1 = wears that team's kit, 2 = referee, 3 = goalkeeper, -1 = unknown.
    shirts: the two team kits, then every other shirt found.
    """
    colours = np.array([_median(p.colours) for p in pieces]).reshape(-1, 3)
    d = _colour_distance(colours, shirts)
    unknown = np.isnan(d[:, 0])
    team = np.where(unknown, 0, d[:, :2].argmin(axis=1))
    is_team = d[:, :2].min(axis=1) <= KIT_DISTANCE
    shirt = np.where(unknown, 0, d.argmin(axis=1))
    frames = np.array([len(p.frames) for p in pieces], float)
    referee = np.array([_referee_share(p) for p in pieces])
    in_goal = np.array([_in_goal_area(p) for p in pieces])

    groups = []
    for i, piece in enumerate(pieces):
        if unknown[i]:
            groups.append(-1)
        elif referee[i] > (0.8 if is_team[i] else 0.5):      # shirt and detector disagree
            groups.append(2)
        elif np.mean(piece.classes == CLASS_GOALKEEPER) > 0.5:
            groups.append(3)
        elif is_team[i]:
            groups.append(int(team[i]))
        else:
            # Someone near the goal could be the keeper or the referee passing by. It is
            # the keeper if this shirt is mostly seen there, or if the detector knows this
            # shirt as a referee's and still doesn't see one here.
            same = (shirt == shirt[i]) & ~unknown & ~is_team
            home = np.average(in_goal[same], weights=frames[same]) >= 0.5
            recognised = np.average(referee[same], weights=frames[same]) >= 0.5
            keeper = in_goal[i] and referee[i] < REFEREE_SHARE and (home or recognised)
            groups.append(3 if keeper else 2)
    return groups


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
    shirts = np.vstack([kits, _learn_other_kits(raw, kits, fps)])
    pieces = [p for track in raw for p in _split_on_colour(track, shirts, fps)]
    pieces = [p for p in pieces if len(p.frames) >= 3]
    groups = _groups(pieces, shirts)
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
            role, team = GOALKEEPER, int(np.nanmedian(p.feet[:, 0]) > LENGTH / 2)
        else:
            c = p.colours[~np.isnan(p.colours).any(axis=1)]
            d = _colour_distance(c, kits)
            confidence = float(np.mean(d.argmin(axis=1) == g)) if len(c) else 0.0
        players.append(Player(number, role, team, confidence,
                              dict(zip(p.frames.tolist(), p.rows.tolist()))))
    return players, kits


def kit_bgr(lab: np.ndarray) -> tuple[int, int, int]:
    pixel = np.uint8([[np.clip(lab, 0, 255)]])
    return tuple(int(v) for v in cv2.cvtColor(pixel, cv2.COLOR_LAB2BGR)[0, 0])
