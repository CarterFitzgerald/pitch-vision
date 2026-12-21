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


def test_white_number_does_not_wash_out_the_shirt():
    frame = np.full((200, 200, 3), (50, 125, 60), np.uint8)
    cv2.rectangle(frame, (85, 50), (115, 140), (30, 30, 150), -1)
    cv2.rectangle(frame, (94, 70), (106, 90), (245, 245, 245), -1)
    expected = cv2.cvtColor(np.uint8([[(30, 30, 150)]]), cv2.COLOR_BGR2LAB)[0, 0]
    np.testing.assert_allclose(jersey_colour(frame, (80, 50, 120, 140)), expected, atol=2)


def test_undetected_referee_near_the_goal_is_not_a_keeper():
    red, blue = (130, 185, 155), (120, 140, 70)
    records = []
    for i in range(200):
        # The referee starts in midfield, then follows play into the left penalty area.
        x = 50 if i < 120 else max(15, 50 - 0.5 * (i - 120))
        records.append(record(squad(i) + [(20, blue, (4, 34)), (21, red, (x, 30))]))
    players, _ = build_players(records, FPS)
    assert [p.team for p in players if p.role == GOALKEEPER] == [0]
    assert [p.team for p in players if p.role == REFEREE] == [-1]


def test_splits_a_track_that_moves_from_referee_to_player():
    red = (130, 185, 155)
    records = []
    for i in range(200):
        people = squad(i, skip=(0,))
        a, b = (0, 21) if i < 100 else (21, 0)
        people += [(a, WHITE_KIT, (45, 20)), (b, red, (46, 20), CLASS_REFEREE)]
        records.append(record(people))
    players, _ = build_players(records, FPS)
    assert len([p for p in players if p.role == REFEREE]) == 1
    assert len([p for p in players if p.role == "player"]) == 10
