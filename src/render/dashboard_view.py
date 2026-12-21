"""Draws the dashboard: annotated video on the left, stats and top-down map on the right."""

from __future__ import annotations

import cv2
import numpy as np

from src.analytics.events import CROSS, FINAL_THIRD, INTERCEPTION, PASS, TACKLE, Event
from src.analytics.movement import track_people
from src.analytics.possession_tracker import ROLLING_SECONDS, possession_share
from src.pipeline.analyse import MatchAnalysis
from src.pitch.template import LENGTH, WIDTH, pitch_polylines
from src.tracking.ball_path import DETECTED
from src.tracking.identity import GOALKEEPER, REFEREE

VIDEO_W, VIDEO_H = 960, 540
PANEL_W = 400
DASHBOARD_SIZE = (VIDEO_W + PANEL_W, VIDEO_H)
TEAM_NAMES = ("Team A", "Team B")
TRAIL_SECONDS = 1.6
CAPTION_SECONDS = 2.0

PANEL_BG = (28, 20, 20)
TEXT, MUTED, RULE = (235, 235, 235), (150, 150, 150), (60, 50, 50)
REFEREE_COLOUR = (0, 220, 255)
BALL_COLOUR = (0, 90, 255)
PITCH_BG, PITCH_LINE = (48, 96, 40), (130, 175, 120)

MAP_X, MAP_Y, MAP_W = 20, 290, PANEL_W - 40
MAP_SCALE = MAP_W / LENGTH
MAP_H = round(WIDTH * MAP_SCALE)


def _text(img, text, pos, scale=0.45, colour=TEXT, thickness=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


def _readable_on(colour) -> tuple[int, int, int]:
    b, g, r = colour
    return (20, 20, 20) if 0.114 * b + 0.587 * g + 0.299 * r > 140 else (255, 255, 255)


def _map_point(xy) -> tuple[int, int]:
    x = np.clip(MAP_X + xy[0] * MAP_SCALE, MAP_X, MAP_X + MAP_W)
    y = np.clip(MAP_Y + xy[1] * MAP_SCALE, MAP_Y, MAP_Y + MAP_H)
    return int(round(x)), int(round(y))


def _known_at(event: Event) -> int:
    """The frame at which an event's outcome is clear."""
    return event.frame if event.end_frame is None else event.end_frame


def _caption(event: Event) -> str:
    team = TEAM_NAMES[event.team]
    if event.type == PASS:
        kind = "Failed pass" if not event.complete else (
            "Progressive pass" if event.progressive else "Pass")
        return f"{kind}, {team}, {event.length:.0f} m"
    if event.type == FINAL_THIRD:
        return f"Final third entry, {team}, {event.corridor}"
    names = {CROSS: "Cross", INTERCEPTION: "Interception", TACKLE: "Tackle"}
    return f"{names.get(event.type, 'Throw-in')}, {team}"


class DashboardView:
    def __init__(self, analysis: MatchAnalysis):
        self.a = analysis
        self.teams = [p.team for p in analysis.possession]
        self._people = [[] for _ in analysis.records]
        for p in analysis.players:
            for frame, row in p.detections.items():
                self._people[frame].append((p, row))
        self._blank = self._blank_panel()
        self._speed, self._running = self._movement()
        self._passes, self._captions = self._events()

    def _movement(self):
        """Speed of each player per frame, and each team's distance and time so far."""
        a, n = self.a, len(self.a.records)
        speed: list[dict[int, float]] = [{} for _ in range(n)]
        running = np.zeros((n, 2, 2))           # frame, team, (metres, seconds)
        for p, track in zip(a.players, track_people(a.players, a.records, a.fps).values()):
            ok = ~np.isnan(track.speed)
            for f, v in zip(track.frames[ok], track.speed[ok]):
                speed[f][p.id] = float(v)
                if p.role != REFEREE and p.team >= 0:
                    running[f, p.team] += (v / a.fps, 1 / a.fps)
        return speed, np.cumsum(running, axis=0)

    def _events(self):
        """Passes completed and attempted by each team so far, and the caption, per frame."""
        n = len(self.a.records)
        passes = np.zeros((n, 2, 2), int)       # frame, team, (completed, attempted)
        captions: list[Event | None] = [None] * n
        # An entry into the final third is shown over the pass that made it.
        for e in sorted(self.a.events, key=lambda e: (_known_at(e), e.type == FINAL_THIRD)):
            f = _known_at(e)
            if e.type == PASS:
                passes[f, e.team] += (bool(e.complete), 1)
            until = min(n, f + int(CAPTION_SECONDS * self.a.fps))
            captions[f:until] = [e] * (until - f)
        return np.cumsum(passes, axis=0), captions

    def draw(self, frame: np.ndarray, i: int) -> np.ndarray:
        return np.hstack([self._video(frame, i), self._panel(i)])

    # ── Video ─────────────────────────────────────────────────────────────────

    def _video(self, frame, i):
        out = cv2.resize(frame, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_AREA)
        scale = np.array([VIDEO_W / frame.shape[1], VIDEO_H / frame.shape[0]])
        holder = self.a.possession[i].player
        for player, row in self._people[i]:
            box = self.a.records[i].boxes[row] * np.tile(scale, 2)
            colour = REFEREE_COLOUR if player.role == REFEREE else self.a.team_colours[player.team]
            cx, foot, w = int((box[0] + box[2]) / 2), int(box[3]), int(box[2] - box[0])
            thick = 3 if player.id == holder else 2
            cv2.ellipse(out, (cx, foot), (max(w, 8), max(w // 3, 3)), 0, -45, 235, colour, thick, cv2.LINE_AA)
            if player.role == REFEREE:
                continue
            label = f"GK {player.id}" if player.role == GOALKEEPER else str(player.id)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            top = foot + 6
            cv2.rectangle(out, (cx - tw // 2 - 3, top), (cx + tw // 2 + 3, top + th + 5), colour, -1)
            _text(out, label, (cx - tw // 2, top + th + 2), 0.36, _readable_on(colour))
        ball = self.a.ball[i]
        if ball is not None:
            x, y = (ball.image * scale).astype(int)
            tip = np.array([(x, y - 7), (x - 8, y - 21), (x + 8, y - 21)])
            if ball.status == DETECTED:
                cv2.fillPoly(out, [tip], BALL_COLOUR, cv2.LINE_AA)
            cv2.polylines(out, [tip], True, (255, 255, 255), 1, cv2.LINE_AA)
        event = self._captions[i]
        if event is not None:
            text = _caption(event)
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (12, VIDEO_H - 40), (tw + 44, VIDEO_H - 12), PANEL_BG, -1)
            cv2.circle(out, (26, VIDEO_H - 26), 6, self.a.team_colours[event.team], -1, cv2.LINE_AA)
            _text(out, text, (38, VIDEO_H - 21), 0.5)
        return out

    # ── Panel ─────────────────────────────────────────────────────────────────

    def _blank_panel(self):
        panel = np.full((VIDEO_H, PANEL_W, 3), PANEL_BG, np.uint8)
        _text(panel, "PITCH VISION", (20, 33), 0.7, (255, 255, 255), 2)
        for y in (66, 186):
            cv2.line(panel, (20, y), (PANEL_W - 20, y), RULE, 1)
        cv2.rectangle(panel, (MAP_X, MAP_Y), (MAP_X + MAP_W, MAP_Y + MAP_H), PITCH_BG, -1)
        for line in pitch_polylines():
            pts = np.array([_map_point(p) for p in line])
            cv2.polylines(panel, [pts], False, PITCH_LINE, 1, cv2.LINE_AA)
        return panel

    def _bar(self, panel, y, label, teams):
        _text(panel, label, (20, y - 7), 0.42, MUTED)
        x0, w, h = 20, PANEL_W - 40, 24
        if not any(t in (0, 1) for t in teams):
            cv2.rectangle(panel, (x0, y), (x0 + w, y + h), RULE, -1)
            _text(panel, "No possession yet", (x0 + 8, y + 17), 0.42, MUTED)
            return
        a, b = possession_share(teams)
        split = x0 + int(w * a / 100)
        for left, right, pct, colour, align_right in (
                (x0, split, a, self.a.team_colours[0], False),
                (split, x0 + w, b, self.a.team_colours[1], True)):
            cv2.rectangle(panel, (left, y), (right, y + h), colour, -1)
            text = f"{pct:.0f}%"
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            if right - left > tw + 12:
                _text(panel, text, (right - tw - 6 if align_right else left + 6, y + 17),
                      0.48, _readable_on(colour))

    def _panel(self, i):
        a, panel = self.a, self._blank.copy()
        seconds = int(i / a.fps)
        _text(panel, f"{seconds // 60:02d}:{seconds % 60:02d}   frame {i}", (20, 54), 0.4, MUTED)
        ball = a.ball[i]
        status, colour = (("Ball: not found", (90, 90, 230)) if ball is None else
                          ("Ball: detected", (90, 210, 90)) if ball.status == DETECTED else
                          ("Ball: estimated", (0, 165, 255)))
        _text(panel, status, (255, 54), 0.42, colour)

        window = int(ROLLING_SECONDS * a.fps)
        self._bar(panel, 90, f"Possession, last {ROLLING_SECONDS:.0f} s",
                  self.teams[max(0, i + 1 - window):i + 1])
        self._bar(panel, 144, "Possession, overall", self.teams[:i + 1])

        now = a.possession[i]
        if now.team == -1:
            who = "Nobody"
        elif now.player is None:
            who = f"{TEAM_NAMES[now.team]} (ball loose)"
        else:
            who = f"{TEAM_NAMES[now.team]}, player {now.player}"
            if now.player in self._speed[i]:
                who += f", {3.6 * self._speed[i][now.player]:.0f} km/h"
        counts = [sum(t == k for t, _ in a.positions[i].values()) for k in (0, 1)]
        metres, seconds = self._running[i, :, 0], self._running[i, :, 1]
        pace = " v ".join(f"{60 * m / s:.0f}" if s > 30 else "-" for m, s in zip(metres, seconds))
        passes = " v ".join(f"{done}/{tried}" for done, tried in self._passes[i])
        for y, label, value in ((203, "In possession", who),
                                (219, "Players in view", f"{counts[0]} v {counts[1]}"),
                                (235, "Metres per min", f"{pace}  (per player)"),
                                (251, "Passes completed", passes)):
            _text(panel, label, (20, y), 0.42, MUTED)
            _text(panel, value, (160, y), 0.42)
        for k, x in ((0, 20), (1, 120)):
            cv2.circle(panel, (x + 5, 271), 5, a.team_colours[k], -1, cv2.LINE_AA)
            _text(panel, TEAM_NAMES[k], (x + 16, 275), 0.42)
        cv2.circle(panel, (225, 271), 4, BALL_COLOUR, -1, cv2.LINE_AA)
        _text(panel, "Ball", (235, 275), 0.42)
        self._map(panel, i)
        return panel

    def _map(self, panel, i):
        a = self.a
        for pid, (team, xy) in a.positions[i].items():
            cv2.circle(panel, _map_point(xy), 5, a.team_colours[team], -1, cv2.LINE_AA)
            cv2.circle(panel, _map_point(xy), 5, (20, 20, 20), 1, cv2.LINE_AA)
            if pid == a.possession[i].player:
                cv2.circle(panel, _map_point(xy), 8, (255, 255, 255), 1, cv2.LINE_AA)
        start = max(0, i - int(TRAIL_SECONDS * a.fps))
        for k in range(start + 1, i + 1):
            if a.ball[k - 1] is None or a.ball[k] is None:
                continue
            age = (k - start) / max(1, i - start)
            colour = tuple(int(p + (c - p) * age) for p, c in zip(PITCH_BG, BALL_COLOUR))
            cv2.line(panel, _map_point(a.ball[k - 1].pitch), _map_point(a.ball[k].pitch),
                     colour, 2, cv2.LINE_AA)
        if a.ball[i] is not None:
            cv2.circle(panel, _map_point(a.ball[i].pitch), 4, BALL_COLOUR, -1, cv2.LINE_AA)
            cv2.circle(panel, _map_point(a.ball[i].pitch), 4, (255, 255, 255), 1, cv2.LINE_AA)
