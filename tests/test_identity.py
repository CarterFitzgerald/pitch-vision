import cv2
import numpy as np

from src.analytics.teams import jersey_colour
from src.pipeline.records import CLASS_REFEREE
from src.tracking.identity import GOALKEEPER, REFEREE, build_players
from tests.helpers import BLACK_KIT, FPS, GREEN_KIT, WHITE_KIT, record


def squad(i, skip=()):
    people = [(k, WHITE_KIT, (35 + 4 * k, 10 + 10 * k + 0.02 * i)) for k in range(5)]
    people += [(k + 5, GREEN_KIT, (50 + 4 * k, 12 + 10 * k - 0.02 * i)) for k in range(5)]
    return [p for p in people if p[0] not in skip]


def test_teams_keeper_and_referee():
    records = [record(squad(i) + [(20, BLACK_KIT, (12, 34)),
                                  (21, BLACK_KIT, (52, 30), CLASS_REFEREE)]) for i in range(60)]
    players, _ = build_players(records, FPS)
    outfield = [p for p in players if p.role == "player"]
    assert sorted(p.team for p in outfield) == [0] * 5 + [1] * 5
    keeper = next(p for p in players if p.role == GOALKEEPER)
    assert keeper.team == 0                     # the team on the left
    assert [p.team for p in players if p.role == REFEREE] == [-1]


def test_rejoins_a_player_who_returns_with_a_new_track_id():
    records = []
    for i in range(100):
        people = squad(i, skip=(0,))
        if i < 40 or i > 60:
            people.append((0 if i < 40 else 99, WHITE_KIT, (35 + 0.04 * i, 10)))
        records.append(record(people))
    players, _ = build_players(records, FPS)
    assert len(players) == 10


def test_splits_a_track_that_swaps_teams():
    records = []
    for i in range(100):
        people = squad(i, skip=(0, 5))
        a, b = (0, 5) if i < 50 else (5, 0)     # the tracker mixes up two players
        people += [(a, WHITE_KIT, (45, 20)), (b, GREEN_KIT, (46, 20))]
        records.append(record(people))
    players, _ = build_players(records, FPS)
    assert len(players) == 10
    assert all(p.confidence > 0.95 for p in players)


def test_green_shirt_is_not_mistaken_for_grass():
    frame = np.full((200, 200, 3), (50, 125, 60), np.uint8)
    cv2.rectangle(frame, (85, 50), (115, 140), (120, 250, 170), -1)
    expected = cv2.cvtColor(np.uint8([[(120, 250, 170)]]), cv2.COLOR_BGR2LAB)[0, 0]
    np.testing.assert_allclose(jersey_colour(frame, (80, 50, 120, 140)), expected, atol=2)
