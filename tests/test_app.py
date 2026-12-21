"""The Streamlit dashboard: figures worked out from exported files, and the pages themselves."""

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.app import charts
from src.app.data import (attacking_right, corridor_entries, list_matches, load_match,
                          possession_over_time, team_figures)
from src.pipeline.analyse import analyse
from src.pipeline.export import export
from src.pitch.mapper import project
from tests.helpers import FPS, GREEN_KIT, WHITE_KIT, camera, record


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    """One clip with a single pass by Team A from (40, 10) to (46, 20)."""
    people = [(k, WHITE_KIT, (40 + 6 * k, 10 + 10 * k)) for k in range(5)]
    people += [(k + 5, GREEN_KIT, (45 + 6 * k, 5 + 10 * k)) for k in range(5)]
    records = []
    for i in range(100):
        t = np.clip((i - 30) / 20, 0, 1)
        ball = project(camera(), np.array([[40 + 6 * t, 10.5 + 10 * t]]))[0]
        records.append(record(people, [(*ball, 0.9)]))
    folder = tmp_path_factory.mktemp("output")
    export(analyse(records, FPS), folder / "clip")
    (folder / "older_run").mkdir()                  # made before events.csv existed
    (folder / "older_run" / "summary.json").write_text("{}")
    return folder


def test_figures(output):
    assert list_matches(output) == ["clip"]
    match = load_match(output, "clip")
    a, b = team_figures(match, "A"), team_figures(match, "B")
    assert (a["passes"], a["completed"], a["accuracy"]) == (1, 1, 100)
    assert b["passes"] == 0 and b["accuracy"] is None
    assert a["possession"] + b["possession"] == pytest.approx(100)
    assert team_figures(match.between(3, 4), "A")["passes"] == 0


def test_tables(output):
    match = load_match(output, "clip")
    shares = possession_over_time(match, 1)
    assert np.allclose(shares[["A", "B", "nobody"]].sum(axis=1), 100)
    assert list(corridor_entries(match).index) == ["left", "centre", "right"]
    flipped = attacking_right(match.events.assign(team="B"))
    assert flipped.x_m.iloc[0] == pytest.approx(105 - match.events.x_m.iloc[0])


def test_charts_cope_with_no_events(output):
    match = load_match(output, "clip")
    none = match.events.iloc[:0]
    charts.pass_map(none, "A")
    charts.event_timeline(none)
    drawn = charts.pass_map(match.events, "A")
    assert any(t.name in ("Completed", "Progressive") for t in drawn.data)


def test_app_runs(output, monkeypatch):
    monkeypatch.setenv("PITCH_VISION_OUTPUT", str(output))
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Match", "Passing", "Players", "Tactics", "Export"]
    app.sidebar.slider[0].set_value((3, 4)).run()   # a stretch with no events
    assert not app.exception


def test_app_without_any_matches(tmp_path, monkeypatch):
    monkeypatch.setenv("PITCH_VISION_OUTPUT", str(tmp_path))
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not app.exception and app.info
