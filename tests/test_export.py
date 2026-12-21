import csv
import json

import numpy as np

from src.pipeline.analyse import analyse
from src.pipeline.export import export
from tests.helpers import FPS, GREEN_KIT, WHITE_KIT, camera, record
from src.pitch.mapper import project


def test_writes_every_file(tmp_path):
    records = []
    for i in range(100):
        people = [(k, WHITE_KIT, (35 + 4 * k + 0.1 * i, 10 + 10 * k)) for k in range(5)]
        people += [(k + 5, GREEN_KIT, (55 + 4 * k, 12 + 10 * k)) for k in range(5)]
        ball = project(camera(), np.array([[35 + 0.1 * i, 10.5]]))[0]
        records.append(record(people, [(*ball, 0.9)]))
    folder = export(analyse(records, FPS), tmp_path / "clip")

    summary = json.loads((folder / "summary.json").read_text())
    assert summary["frames"] == 100 and set(summary["teams"]) == {"A", "B"}
    assert abs(summary["teams"]["A"]["metres_per_player_minute"] - 0.1 * FPS * 60) < 20
    with open(folder / "players.csv") as f:
        players = list(csv.DictReader(f))
    assert len(players) == 10 and {p["team"] for p in players} == {"A", "B"}
    with open(folder / "tracks.csv") as f:
        tracks = list(csv.DictReader(f))
    assert {"frame", "player", "x_m", "y_m", "speed_m_s"} <= set(tracks[0])
    with open(folder / "possession.csv") as f:
        assert "A" in {row["team"] for row in csv.DictReader(f)}
    with open(folder / "events.csv") as f:
        assert {"type", "team", "player", "progressive", "corridor"} <= set(next(csv.reader(f)))
    assert (folder / "pass_map.png").stat().st_size > 1000
    assert "passes_completed" in summary["teams"]["A"]
    with open(folder / "ball.csv") as f:
        assert sum(1 for _ in f) == 101
