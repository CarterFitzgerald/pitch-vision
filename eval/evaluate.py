"""
Scores the pipeline against hand-labelled frames. Run from the repo root:

    python -m eval.evaluate                  # every labelled clip
    python -m eval.evaluate match_2          # one clip
    python -m eval.evaluate --reuse          # skip detection, reuse the last run's
    python -m eval.evaluate --ball-model runs/.../best.pt --ball-size 2560
                                             # try other ball weights or frame size

Labels for data/video/<name>.mp4 live in eval/labels:

<name>.csv         ball centre in source pixels and the team in possession
                   ("left" = defends the left goal). Blank = not judged.
<name>_people.csv  feet position in source pixels and the role of each person:
                   left, right, left_keeper, right_keeper or referee.
<name>_events.csv  every pass inside the "checked" frame ranges: the frame it was kicked,
                   the team, and whether a team-mate received it. "unclear" ranges
                   aren't scored. Crosses and throw-ins are listed too: they aren't
                   passes, so detecting one as a pass counts as a false pass.

--reuse is only right when nothing in the first pass (collect.py, the pitch mapper,
the tracker, shirt colours or the models) has changed since the saved run.
"""

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

from dashboard import BALL_MODEL_PATH, PITCH_MODEL_PATH, PLAYERS_MODEL_PATH
from src.analytics.events import PASS
from src.pipeline.analyse import MatchAnalysis, analyse
from src.pipeline.collect import BALL_SIZE, collect
from src.pipeline.records import foot_points
from src.pipeline.video import Video
from src.tracking.identity import GOALKEEPER, REFEREE

VIDEOS = Path("data/video")
LABELS = Path(__file__).with_name("labels")
CACHE = Path("output/eval_cache")
BALL_TOLERANCE = 15          # pixels at 1080p, scaled to the height of the video
PERSON_TOLERANCE = 20        # likewise
PASS_TOLERANCE = 0.8         # seconds between the real and the detected kick
TEAMS = {"left": 0, "right": 1}

# (frame, correct) for each judged label
Results = list[tuple[int, bool]]


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def score_ball(rows, analysis: MatchAnalysis, step: int, scale: float) -> Results:
    out = []
    for row in rows:
        if row["ball_x"]:
            frame = int(row["frame"])
            truth = np.array([float(row["ball_x"]), float(row["ball_y"])])
            found = analysis.ball[frame // step]
            out.append((frame, found is not None and bool(
                np.linalg.norm(found.image - truth) <= BALL_TOLERANCE * scale)))
    return out


def score_possession(rows, analysis: MatchAnalysis, step: int) -> Results:
    return [(int(r["frame"]),
             analysis.possession[int(r["frame"]) // step].team == TEAMS[r["possession"]])
            for r in rows if r["possession"]]


def _role_name(player) -> str:
    if player.role == REFEREE:
        return "referee"
    side = "left" if player.team == 0 else "right"
    return f"{side}_keeper" if player.role == GOALKEEPER else side


def score_people(rows, analysis: MatchAnalysis, step: int, scale: float) -> dict[str, Results]:
    """Is each labelled person tracked and given the right role?"""
    out: dict[str, Results] = {"outfield": [], "keeper": [], "referee": []}
    for row in rows:
        frame = int(row["frame"])
        i = frame // step
        truth = np.array([float(row["x"]), float(row["y"])])
        best, name = PERSON_TOLERANCE * scale, None
        for p in analysis.players:
            if i in p.detections:
                foot = foot_points(analysis.records[i].boxes[p.detections[i]])[0]
                gap = np.linalg.norm(foot - truth)
                if gap <= best:
                    best, name = gap, _role_name(p)
        group = row["role"].split("_")[-1]
        out[group if group in out else "outfield"].append((frame, name == row["role"]))
    return out


def score_passes(rows, analysis: MatchAnalysis, step: int):
    """Returns (found, right outcome, false passes). A real pass is found if one is detected
    for the same team at that time; each detected pass can match only one real pass."""
    ranges = {kind: [(int(r["frame"]) // step, int(r["end_frame"]) // step)
                     for r in rows if r["kind"] == kind] for kind in ("checked", "unclear")}

    def inside(frame, kind):
        return any(a <= frame < b for a, b in ranges[kind])

    spare = [e for e in analysis.events if e.type == PASS and inside(e.frame, "checked")]
    slack = PASS_TOLERANCE * analysis.fps
    found, outcome = [], []
    for r in (r for r in rows if r["kind"] == "pass"):
        frame, team = int(r["frame"]) // step, TEAMS[r["team"]]
        # Anywhere during the detected pass counts, in case the ball was hidden at the kick.
        fits = [e for e in spare if e.team == team
                and e.frame - slack <= frame <= max(e.frame + slack, e.end_frame)]
        best = min(fits, key=lambda e: abs(e.frame - frame), default=None)
        found.append((int(r["frame"]), best is not None))
        if best is not None:
            spare = [e for e in spare if e is not best]
            if r["complete"]:
                outcome.append((int(r["frame"]), best.complete == (r["complete"] == "yes")))
    return found, outcome, [e.frame * step for e in spare if not inside(e.frame, "unclear")]


def _show(name: str, results: Results) -> None:
    if not results:
        return
    good = sum(ok for _, ok in results)
    wrong = sorted({i for i, ok in results if not ok})
    print(f"  {name:<22}{good}/{len(results)} ({100 * good / len(results):.0f}%)"
          + (f"  wrong at frames {wrong}" if wrong else ""))


def evaluate(name: str, analysis: MatchAnalysis, step: int, height: int) -> None:
    scale = height / 1080
    rows = _rows(LABELS / f"{name}.csv")
    print(name)
    _show("ball position", score_ball(rows, analysis, step, scale))
    _show("team in possession", score_possession(rows, analysis, step))
    people = score_people(_rows(LABELS / f"{name}_people.csv"), analysis, step, scale)
    for group, results in people.items():
        _show(f"role: {group}", results)
    events = _rows(LABELS / f"{name}_events.csv")
    if events:
        found, outcome, false = score_passes(events, analysis, step)
        _show("passes found", found)
        _show("pass outcome", outcome)
        real = [r for r in events if r["kind"] == "pass"]
        got = [e for e in analysis.events if e.type == PASS]
        print(f"  {'passes in the clip':<22}{len(real)} by eye, {len(got)} detected")
        print(f"  {'false passes':<22}{len(false)}" + (f"  at frames {false}" if false else ""))
    mapped = np.mean([r.pitch_to_image is not None for r in analysis.records])
    print(f"  {'pitch mapped':<22}{100 * mapped:.0f}% of frames (not checked against labels)")


def main() -> None:
    labelled = sorted(p.stem for p in LABELS.glob("*.csv") if not p.stem.endswith(("_people", "_events")))
    parser = argparse.ArgumentParser(description="Score the pipeline on labelled clips.")
    parser.add_argument("names", nargs="*", help="video names without .mp4 (default: all labelled)")
    parser.add_argument("--reuse", action="store_true", help="reuse detections from the last run")
    parser.add_argument("--ball-model", default=BALL_MODEL_PATH, help="ball weights to score")
    parser.add_argument("--ball-size", type=int, default=BALL_SIZE,
                        help="width frames are scaled to for the ball model")
    args = parser.parse_args()
    # Anything but the defaults gets its own saved detections, named after the training
    # run: .../<run>/weights/best.pt
    cache = CACHE
    if (args.ball_model, args.ball_size) != (BALL_MODEL_PATH, BALL_SIZE):
        cache = CACHE / f"{Path(args.ball_model).parents[1].name}_{args.ball_size}"

    models = None
    for name in args.names or labelled:
        path = VIDEOS / f"{name}.mp4"
        video = Video(str(path))
        saved = cache / f"{name}.pkl"
        if args.reuse and saved.exists():
            records, fps = pickle.loads(saved.read_bytes())
        else:
            from ultralytics import YOLO

            models = models or [YOLO(m) for m in
                                (PLAYERS_MODEL_PATH, args.ball_model, PITCH_MODEL_PATH)]
            records, fps = collect(str(path), *models, ball_size=args.ball_size)
            cache.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(pickle.dumps((records, fps)))
        evaluate(name, analyse(records, fps), video.step, video.size[1])


if __name__ == "__main__":
    main()
