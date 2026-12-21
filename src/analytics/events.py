"""
Turns possession into match events: passes, interceptions, tackles and entries into
the final third.

Possession says which player controls the ball in each frame. Between one player's
control and the next, the ball was either passed or lost:

- to a team-mate: a completed pass
- to an opponent, after travelling some way: a failed pass and an interception
- to an opponent, at close range: a tackle
- off the pitch: a failed pass

The end of a pass is where the next player takes control. Quick touches (headers,
first-time passes) count as control lasting one frame.

The ball path sometimes jumps to another object for a moment, or is a guess while the
ball is hidden. Links that need an impossible speed, or where the ball was hardly
seen, don't become events. Nor does anything while the detector is unsure of the ball for
seconds on end: that is mostly stoppages, when the ball is held or out of view and the
path follows boots and marks instead.

Passes are counted the way Opta does: through balls, goal kicks, free kicks and short
corners are passes, while crosses and throw-ins are separate events.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.analytics.possession_tracker import Positions, Possession
from src.analytics.touches import Touch
from src.pitch.template import LENGTH, PENALTY_DEPTH, PENALTY_WIDTH, WIDTH

PASS, CROSS, THROW_IN = "pass", "cross", "throw_in"
INTERCEPTION, TACKLE, FINAL_THIRD = "interception", "tackle", "final_third_entry"

MIN_PASS = 3.0              # metres between the two players; closer is a scramble
MIN_FAILED_PASS = 5.0       # metres the ball travels before losing it counts as a pass
MIN_TRAVEL = 1.5            # metres the ball must move in a completed pass
MAX_PASS_SPEED = 40.0       # m/s from kick to receipt; faster means one end is wrong
MAX_PASS_SECONDS = 6.0      # longer without a controlled touch and the link is a guess
PASSING_BY_SECONDS = 0.5    # control this short may be the ball just rolling past
PASSING_BY_SPEED = 5.0      # m/s, on both sides of the spell
PASSING_BY_TURN = 20.0      # degrees
MIN_SEEN = 0.2              # share of a pass during which the ball is really detected
MIN_CONFIDENCE = 0.42       # mean ball confidence around an event, missing frames being 0
CONFIDENCE_SECONDS = 1.5    # counted this long before and after it
CROWD = 7                   # this many players around the ball at both ends is a scramble,
CROWD_RADIUS = 8.0          # metres; not a pass, but the ball bouncing between bodies
THROW_IN_MARGIN = 0.3       # metres outside the touchline a thrower stands
OUT_SECONDS = 0.3           # time beyond a line that shows the ball is out
TOUCH_MARGIN_SECONDS = 0.2
OUT_MARGIN = 0.7            # metres, for mapping error
PROGRESSIVE = 10.0          # metres closer to the middle of the opponent's goal
FINAL_THIRD_X = LENGTH * 2 / 3
RESET = 3.0                 # metres back out of the final third before a new entry counts
MAX_RUN = 8.0               # m/s, for spotting one player tracked under two ids


@dataclass
class Event:
    type: str
    frame: int                          # when it starts; for a pass, the kick
    team: int
    player: Optional[int]
    start: np.ndarray                   # metres
    end: Optional[np.ndarray] = None
    end_frame: Optional[int] = None
    complete: Optional[bool] = None     # passes, crosses and throw-ins
    receiver: Optional[int] = None      # team-mate who receives it, if completed
    progressive: bool = False
    corridor: str = ""                  # final third entries: left, centre or right
    method: str = ""                    # final third entries: pass or carry

    @property
    def length(self) -> Optional[float]:
        return None if self.end is None else float(np.linalg.norm(self.end - self.start))


@dataclass
class Spell:
    """One player's unbroken control of the ball. Frames are inclusive."""
    team: int
    player: int
    start: int
    end: int


def attacking(xy: np.ndarray, team: int) -> np.ndarray:
    """Position seen by the team in question: x runs towards the goal it attacks."""
    xy = np.asarray(xy, float)
    return xy if team == 0 else np.array([LENGTH, WIDTH]) - xy


def _same_person(a: Spell, b: Spell, positions: list[Positions], seen, fps: float) -> bool:
    """One player whose id changed: the first id is gone before the second appears nearby."""
    if a.player == b.player:
        return True
    last, first = seen[a.player][1], seen[b.player][0]
    if a.team != b.team or last >= first:
        return False
    gap = np.linalg.norm(positions[last][a.player][1] - positions[first][b.player][1])
    return gap <= 2.0 + MAX_RUN * (first - last) / fps


def _went_out(balls, start: int, end: int, fps: float) -> Optional[int]:
    """First frame of a spell off the pitch. The far touchline isn't checked, because a
    high ball also appears beyond it."""
    run = 0
    for i in range(start, end):
        b = balls[i]
        if b is None:
            continue
        out = (b[0] < -OUT_MARGIN or b[0] > LENGTH + OUT_MARGIN or b[1] > WIDTH + OUT_MARGIN)
        run = run + 1 if out else 0
        if run >= OUT_SECONDS * fps:
            return i - run + 1
    return None


def _rolls_past(s: Spell, balls, fps: float) -> bool:
    """The ball kept its speed and direction, so nobody touched it."""
    k = max(2, round(0.2 * fps))
    if s.end == s.start or s.end - s.start >= PASSING_BY_SECONDS * fps:
        return False
    if s.start < k or s.end + k >= len(balls):
        return False
    points = [balls[i] for i in (s.start - k, s.start, s.end, s.end + k)]
    if any(p is None for p in points):
        return False
    v_in, v_out = ((points[b] - points[a]) * fps / k for a, b in ((0, 1), (2, 3)))
    before, after = np.linalg.norm(v_in), np.linalg.norm(v_out)
    if min(before, after) < PASSING_BY_SPEED or after > 1.3 * before:
        return False
    return bool(np.degrees(np.arccos(np.clip(v_in @ v_out / (before * after), -1, 1))) < PASSING_BY_TURN)


def _reachable(a: Spell, b: Spell, jumps: np.ndarray) -> bool:
    return jumps[b.start] == jumps[a.end]


def _drop_jumps(spells: list[Spell], jumps: np.ndarray, fps: float) -> list[Spell]:
    """Drops a short spell that the ball path jumped to and then jumped back from."""
    out: list[Spell] = []
    for k, s in enumerate(spells):
        after = spells[k + 1] if k + 1 < len(spells) else None
        if (out and after and s.end - s.start < fps
                and after.start - out[-1].end <= MAX_PASS_SECONDS * fps
                and not _reachable(out[-1], s, jumps) and not _reachable(s, after, jumps)):
            continue
        out.append(s)
    return out


def control_spells(balls, positions, possession, touches, jumped, fps) -> list[Spell]:
    """Each player's time on the ball, with short gaps (a dribble) joined up."""
    seen: dict[int, list[int]] = {}
    for i, people in enumerate(positions):
        for pid in people:
            seen.setdefault(pid, [i, i])[1] = i
    raw: list[Spell] = []
    for i, p in enumerate(possession):
        if p.player is None:
            continue
        if raw and raw[-1].player == p.player and raw[-1].end == i - 1:
            raw[-1].end = i
        else:
            raw.append(Spell(p.team, p.player, i, i))
    raw = [s for s in raw if not _rolls_past(s, balls, fps)]
    # Someone else's touch right beside a spell of control is the same moment.
    margin = round(TOUCH_MARGIN_SECONDS * fps)
    raw += [Spell(t.team, t.player, t.frame, t.frame) for t in touches
            if t.player in positions[t.frame]
            and not any(s.start - margin <= t.frame <= s.end + (margin if s.player != t.player else 0)
                        for s in raw)]
    raw.sort(key=lambda s: s.start)

    spells: list[Spell] = []
    for now in _drop_jumps(raw, jumped, fps):
        last = spells[-1] if spells else None
        if (last and _same_person(last, now, positions, seen, fps)
                and now.start - last.end <= MAX_PASS_SECONDS * fps
                and _went_out(balls, last.end + 1, now.start, fps) is None):
            last.end, last.player = now.end, now.player
        else:
            spells.append(now)
    return spells


def _is_progressive(start, end, team) -> bool:
    goal = np.array([LENGTH, WIDTH / 2])
    before, after = (np.linalg.norm(goal - attacking(p, team)) for p in (start, end))
    return bool(before - after >= PROGRESSIVE)


def _kind(start, end, feet, team) -> str:
    """Tells crosses and throw-ins from passes. start, end: the ball; feet: the passer."""
    if feet[1] < -THROW_IN_MARGIN or feet[1] > WIDTH + THROW_IN_MARGIN:
        return THROW_IN
    (x0, y0), (x1, y1) = attacking(start, team), attacking(end, team)
    wide = abs(y0 - WIDTH / 2) > PENALTY_WIDTH / 2 and x0 > FINAL_THIRD_X
    into_box = abs(y1 - WIDTH / 2) < PENALTY_WIDTH / 2 and x1 > LENGTH - PENALTY_DEPTH
    return CROSS if wide and into_box else PASS


def _crowded(ball, people) -> bool:
    return sum(np.linalg.norm(xy - ball) < CROWD_RADIUS for _, xy in people.values()) >= CROWD


def _passes(spells, balls, positions, confidence, jumps, fps) -> list[Event]:
    events, seen = [], np.r_[0, np.cumsum(np.asarray(confidence) > 0)]
    for k, a in enumerate(spells):
        b = spells[k + 1] if k + 1 < len(spells) else None
        start = balls[a.end]
        stop = b.start if b else len(balls)
        out = _went_out(balls, a.end + 1, min(stop, a.end + int(MAX_PASS_SECONDS * fps)), fps)
        until = out if out is not None else (b.start if b else a.end)
        if (jumps[until] != jumps[a.end]
                or seen[until + 1] - seen[a.end] < MIN_SEEN * (until + 1 - a.end)):
            continue
        if out is not None:
            if np.linalg.norm(balls[out] - start) >= MIN_FAILED_PASS:
                kind = _kind(start, balls[out], positions[a.end][a.player][1], a.team)
                events.append(Event(kind, a.end, a.team, a.player, start, balls[out], out, False))
            continue
        if b is None or b.start - a.end > MAX_PASS_SECONDS * fps:
            continue
        end = balls[b.start]
        if np.linalg.norm(end - start) > 2.0 + MAX_PASS_SPEED * (b.start - a.end) / fps:
            continue
        if _crowded(start, positions[a.end]) and _crowded(end, positions[b.start]):
            continue
        kind = _kind(start, end, positions[a.end][a.player][1], a.team)
        if a.team == b.team:
            gap = np.linalg.norm(positions[a.end][a.player][1] - positions[b.start][b.player][1])
            if gap >= MIN_PASS and np.linalg.norm(end - start) >= MIN_TRAVEL:
                events.append(Event(kind, a.end, a.team, a.player, start, end, b.start, True, b.player,
                                    kind == PASS and _is_progressive(start, end, a.team)))
        elif np.linalg.norm(end - start) >= MIN_FAILED_PASS:
            events.append(Event(kind, a.end, a.team, a.player, start, end, b.start, False))
            events.append(Event(INTERCEPTION, b.start, b.team, b.player, end))
        else:
            events.append(Event(TACKLE, b.start, b.team, b.player, end))
    return events


def _final_third_entries(balls, spells, jumps, fps) -> list[Event]:
    """A team brings the ball into the final third, having controlled it outside earlier
    in the same move. Winning the ball there isn't an entry."""
    events, outside = [], False
    for k, s in enumerate(spells):
        last = spells[k - 1] if k else None
        if (last is None or last.team != s.team or s.start - last.end > MAX_PASS_SECONDS * fps
                or not _reachable(last, s, jumps)
                or _went_out(balls, last.end + 1, s.start, fps) is not None):
            outside, last = False, None
        # From the moment the previous player let go, so passes are covered too.
        crossed = None
        for i in range(last.end + 1 if last else s.start, s.end + 1):
            if balls[i] is None:
                continue
            x, y = attacking(balls[i], s.team)
            if x < FINAL_THIRD_X:
                crossed = None
                outside = outside or (i >= s.start and x < FINAL_THIRD_X - RESET)
                continue
            crossed = i if crossed is None else crossed
            if outside and i >= s.start:
                y = np.clip(attacking(balls[crossed], s.team)[1], 0, WIDTH - 1e-6)
                carried = crossed >= s.start
                events.append(Event(
                    FINAL_THIRD, crossed, s.team, s.player if carried else last.player,
                    balls[crossed], balls[i], i, receiver=None if carried else s.player,
                    corridor=("left", "centre", "right")[int(3 * y / WIDTH)],
                    method="carry" if carried else "pass"))
                outside = False
    return events


def find_events(balls: list[Optional[np.ndarray]], positions: list[Positions],
                possession: list[Possession], touches: list[Touch],
                confidence: np.ndarray, jumped: np.ndarray, fps: float) -> list[Event]:
    """
    balls:      ball position in metres per frame, or None when unknown
    confidence: of the ball detection in each frame, 0 where it was estimated or missing
    jumped:     frames where the ball path moves impossibly fast (see touches.find_jumps)
    """
    jumps = np.r_[0, np.cumsum(jumped)]             # so any stretch can be checked at once
    spells = control_spells(balls, positions, possession, touches, jumps, fps)
    events = (_passes(spells, balls, positions, confidence, jumps, fps)
              + _final_third_entries(balls, spells, jumps, fps))
    total, margin = np.r_[0, np.cumsum(confidence)], round(CONFIDENCE_SECONDS * fps)

    def ball_is_clear(e: Event) -> bool:
        first = max(0, e.frame - margin)
        last = min(len(balls), (e.end_frame or e.frame) + margin + 1)
        return total[last] - total[first] >= MIN_CONFIDENCE * (last - first)

    return sorted(filter(ball_is_clear, events), key=lambda e: e.frame)


@dataclass
class PassStats:
    attempted: int
    completed: int
    progressive: int
    crosses: int
    interceptions: int
    tackles: int
    entries: dict[str, int]             # corridor -> final third entries

    @property
    def accuracy(self) -> Optional[float]:
        return 100 * self.completed / self.attempted if self.attempted else None


def team_stats(events: list[Event], team: int) -> PassStats:
    mine = [e for e in events if e.team == team]
    passes = [e for e in mine if e.type == PASS]
    return PassStats(
        attempted=len(passes),
        completed=sum(bool(e.complete) for e in passes),
        progressive=sum(e.progressive for e in passes),
        crosses=sum(e.type == CROSS for e in mine),
        interceptions=sum(e.type == INTERCEPTION for e in mine),
        tackles=sum(e.type == TACKLE for e in mine),
        entries={c: sum(e.type == FINAL_THIRD and e.corridor == c for e in mine)
                 for c in ("left", "centre", "right")},
    )
