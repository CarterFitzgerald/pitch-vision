"""
Builds extra ball training data from your own match videos. Run from the repo root:

    python -m src.training.ball_data sample data/video/full_match.mp4 data/video/full_match_3.mp4
    python -m src.training.ball_data label
    python -m src.training.ball_data build

sample  picks frames from all over each video and guesses where the ball is. The
        sections used for scoring (eval/labels) are found and left out, and a video
        containing the final test clip is refused, so scores stay honest.
label   shows each frame for you to confirm or correct. Saved after every frame, so
        you can stop and carry on later.
build   cuts the frames into training tiles and combines them with data/ball.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

FRAMES = Path("data/ball_match")             # sampled frames and their labels
DATASET = Path("data/ball_combined")         # what train_ball.py reads
ROBOFLOW = Path("data/ball")
CLIPS = Path("data/video")
EVAL_LABELS = Path("eval/labels")
FINAL_TEST = "match_3"                       # never trained on, not even its own match

POOL = 3                    # frames examined for each one kept
MIN_PEOPLE = 8              # fewer means half-time, a replay or a close-up
GUESS_SIZE = 2560           # finds more balls than the pipeline's size, and more lookalikes
LOOK_AHEAD = 4              # second view of each frame, to see what moves
CLIP_MARGIN = 10.0          # seconds left out either side of a scoring clip
VALIDATION_SHARE = 0.2      # the last part of each match
ROBOFLOW_VALIDATION = 3     # source clips held out for validation
ROBOFLOW_EXCLUDED = {"08fd33_0"}      # the same match as match_2, which is used for scoring


# --- sample -----------------------------------------------------------------

def _thumbnail(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32)
    return ((small - small.mean()) / (small.std() + 1e-6)).ravel()


def _thumbnails(path: Path, every: float) -> tuple[np.ndarray, np.ndarray]:
    """Times in seconds and a tiny normalised image for each."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(every * fps))
    times, thumbs, index = [], [], 0
    while cap.grab():
        if index % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                times.append(index / fps)
                thumbs.append(_thumbnail(frame))
        index += 1
    cap.release()
    return np.array(times), np.array(thumbs)


def locate_clip(video, clip) -> tuple[float, float] | None:
    """
    Where a clip was cut from a video, as (start, end) seconds, or None.
    video, clip: (times, thumbnails). One view of a pitch looks much like another, so
    a match needs many moments that all agree on the same start time.
    """
    (times, thumbs), (clip_times, clip_thumbs) = video, clip
    likeness = thumbs @ clip_thumbs.T / thumbs.shape[1]
    best = likeness.argmax(axis=1)
    good = likeness[np.arange(len(times)), best] > 0.9
    if not good.any():
        return None
    starts = np.sort(times[good] - clip_times[best[good]])
    # Largest group of start times within half a second of each other.
    counts = np.searchsorted(starts, starts + 0.5, side="right") - np.arange(len(starts))
    votes, first = counts.max(), int(counts.argmax())
    spacing = float(np.median(np.diff(times)))
    if votes < 0.3 * clip_times[-1] / spacing:
        return None
    start = float(np.median(starts[first:first + votes]))
    return start, start + float(clip_times[-1])


def _reserved(video: Path) -> list[tuple[float, float]]:
    """Sections of the video that must not be trained on."""
    scoring = sorted({p.stem.removesuffix("_people") for p in EVAL_LABELS.glob("*.csv")})
    print(f"{video.name}: looking for the scoring clips (takes a few minutes) ...", flush=True)
    whole = _thumbnails(video, 1.0)
    sections = []
    for name in [FINAL_TEST, *scoring]:
        clip = CLIPS / f"{name}.mp4"
        if not clip.exists():
            raise SystemExit(f"{clip} is needed to make sure it isn't trained on.")
        found = locate_clip(whole, _thumbnails(clip, 0.2))
        if found is None:
            continue
        if name == FINAL_TEST:
            raise SystemExit(f"{video.name} contains {clip.name}, the final test clip, so it "
                             "can't be used for training. Run again without it.")
        print(f"  {clip.name} was cut from {found[0]:.0f}-{found[1]:.0f} s; leaving that out")
        sections.append((found[0] - CLIP_MARGIN, found[1] + CLIP_MARGIN))
    if not sections:
        print("  no scoring clip found in this video")
    return sections


def sample(videos: list[Path], count: int) -> None:
    from ultralytics import YOLO

    from dashboard import BALL_MODEL_PATH, PLAYERS_MODEL_PATH
    from src.pipeline.collect import BALL_CONF, BALL_IOU, MODEL_SIZE, PLAYERS_CONF
    from src.pipeline.records import CLASS_BALL

    reserved = {v: _reserved(v) for v in videos}        # check every video before any work
    ball_model, players_model = YOLO(BALL_MODEL_PATH), YOLO(PLAYERS_MODEL_PATH)
    for video in videos:
        folder = FRAMES / video.stem
        if (folder / "frames.json").exists():
            print(f"{video.name}: already sampled, skipping. Delete {folder} to start again.")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video))
        fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        rng = random.Random(0)
        edges = np.linspace(0, total - LOOK_AHEAD - 1, POOL * count + 1).astype(int)
        pool = []
        for n, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            index = rng.randrange(a, max(a + 1, b))
            if any(s <= index / fps <= e for s, e in reserved[video]):
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                continue
            people = players_model(frame, conf=PLAYERS_CONF, imgsz=MODEL_SIZE, verbose=False)[0].boxes
            if int((people.cls != CLASS_BALL).sum()) < MIN_PEOPLE:
                continue
            found = ball_model(frame, conf=BALL_CONF, iou=BALL_IOU, imgsz=GUESS_SIZE, verbose=False)[0].boxes
            boxes = np.c_[found.xyxy.cpu().numpy(), found.conf.cpu().numpy()]
            boxes = boxes[np.argsort(-boxes[:, 4])][:8].round(2).tolist()
            pool.append({"frame": index, "time": round(index / fps, 2), "guesses": boxes})
            if n % 50 == 0:
                print(f"\r{video.name}: {100 * n / len(edges):.0f}%", end="", flush=True)
        # Half chosen at random, half where the model is least sure: those teach it most.
        rng.shuffle(pool)
        kept, rest = pool[:count // 2], pool[count // 2:]
        rest.sort(key=lambda p: p["guesses"][0][4] if p["guesses"] else 0.0)
        kept = sorted(kept + rest[:count - len(kept)], key=lambda p: p["frame"])
        for p in kept:
            cap.set(cv2.CAP_PROP_POS_FRAMES, p["frame"])
            for suffix in ("", "_later"):
                ok, frame = cap.read()
                if ok:
                    cv2.imwrite(str(folder / f"{p['frame']:07d}{suffix}.jpg"), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
                for _ in range(LOOK_AHEAD - 1):
                    cap.grab()
        cap.release()
        (folder / "frames.json").write_text(json.dumps(kept))
        print(f"\r{video.name}: saved {len(kept)} frames to {folder}")


# --- label ------------------------------------------------------------------

VIEW = (1200, 675)          # whole frame, left of the window
ZOOM = 600                  # close-up, right of the window
ZOOM_SHARE = 0.055          # width of the close-up as a share of the frame
HELP = ["SPACE  yes, the marked spot is the ball",
        "TAB    mark the next guess",
        "N      no ball visible",
        "S      skip, can't tell",
        "M      show a moment later (what moved?)",
        "B      back one frame",
        "Q      save and quit",
        "",
        "Guess wrong? Click the ball on the left,",
        "then drag a tight box round it here.",
        "A      also a ball, keep going (spare balls)"]


class Labeller:
    def __init__(self, items, labels, save):
        self.items, self.labels, self.save = items, labels, save
        self.drag = self.box = None

    def start(self, item) -> None:
        self.image = cv2.imread(str(item["path"]))
        later = cv2.imread(str(item["path"].with_name(item["path"].stem + "_later.jpg")))
        self.later = self.image if later is None else later
        self.guesses = [g[:4] for g in item["guesses"]]
        self.guess, self.extra, self.show_later, self.drag = 0, [], False, None
        self.box = self.guesses[0] if self.guesses else None
        h, w = self.image.shape[:2]
        self.look_at((self.box[0] + self.box[2]) / 2 if self.box else w / 2,
                     (self.box[1] + self.box[3]) / 2 if self.box else h / 2)

    def look_at(self, x, y) -> None:
        h, w = self.image.shape[:2]
        self.side = w * ZOOM_SHARE
        self.corner = (float(np.clip(x - self.side / 2, 0, w - self.side)),
                       float(np.clip(y - self.side / 2, 0, h - self.side)))

    def to_source(self, x, y) -> tuple[float, float]:
        k = self.side / ZOOM
        return self.corner[0] + (x - VIEW[0]) * k, self.corner[1] + y * k

    def mouse(self, event, x, y, flags, _) -> None:
        in_zoom = x >= VIEW[0] and y < ZOOM
        if event == cv2.EVENT_LBUTTONDOWN and x < VIEW[0] and y < VIEW[1]:
            h, w = self.image.shape[:2]
            self.look_at(x * w / VIEW[0], y * h / VIEW[1])
            self.box = None
        elif event == cv2.EVENT_LBUTTONDOWN and in_zoom:
            self.drag = self.to_source(x, y)
        elif event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP) and self.drag:
            px, py = self.to_source(max(x, VIEW[0]), min(y, ZOOM))
            a, b = self.drag
            self.box = [min(a, px), min(b, py), max(a, px), max(b, py)]
            if event == cv2.EVENT_LBUTTONUP:
                self.drag = None
                if min(self.box[2] - self.box[0], self.box[3] - self.box[1]) < 2:
                    self.box = None             # a click, not a box

    def draw(self, number: int) -> np.ndarray:
        image = self.later if self.show_later else self.image
        h, w = image.shape[:2]
        canvas = np.full((VIEW[1] + 235, VIEW[0] + ZOOM, 3), 30, np.uint8)
        view = cv2.resize(image, VIEW, interpolation=cv2.INTER_AREA)
        x, y = (int(v) for v in self.corner)
        side = int(self.side)
        zoom = cv2.resize(image[y:y + side, x:x + side], (ZOOM, ZOOM), interpolation=cv2.INTER_CUBIC)
        kx, ky, kz = VIEW[0] / w, VIEW[1] / h, ZOOM / side
        cv2.rectangle(view, (int(x * kx), int(y * ky)),
                      (int((x + side) * kx), int((y + side) * ky)), (0, 255, 255), 1)
        for box, colour in [(b, (0, 200, 0)) for b in self.extra] + [(self.box, (0, 0, 255))]:
            if box is not None:
                a, b, c, d = ((v - o) * kz for v, o in zip(box, (x, y, x, y)))
                cv2.rectangle(zoom, (int(a) - 2, int(b) - 2), (int(c) + 2, int(d) + 2), colour, 1)
        canvas[:VIEW[1], :VIEW[0]] = view
        canvas[:ZOOM, VIEW[0]:] = zoom
        title = f"{number + 1} / {len(self.items)}   guess {self.guess + 1 if self.guesses else 0} of {len(self.guesses)}"
        if self.show_later:
            title += "   A MOMENT LATER (press M to go back)"
        cv2.putText(canvas, title, (12, VIEW[1] + 32), 0, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        for i, line in enumerate(HELP):
            at = (12 + (i // 6) * 620, VIEW[1] + 66 + (i % 6) * 28)
            cv2.putText(canvas, line, at, 0, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        return canvas

    def key(self, key: int):
        """Returns "next", "back", "quit" or None. Sets self.answer before "next"."""
        if key == ord("q"):
            return "quit"
        if key == ord("b"):
            return "back"
        if key == ord("m"):
            self.show_later = not self.show_later
        elif key == 9 and self.guesses:
            self.guess = (self.guess + 1) % len(self.guesses)
            self.box = self.guesses[self.guess]
            self.look_at((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)
        elif key == ord("a") and self.box is not None:
            self.extra.append(self.box)
            self.box = None
        elif key == ord(" ") and self.box is not None:
            self.answer = self.extra + [self.box]
            return "next"
        elif key == ord("n"):
            self.answer = self.extra
            return "next"
        elif key == ord("s"):
            self.answer = None
            return "next"
        return None

    def run(self) -> None:
        window = "Label the ball"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window, 1440, 728)
        cv2.setMouseCallback(window, self.mouse)
        done = [item["key"] in self.labels for item in self.items]
        number = done.index(False) if False in done else len(done)
        while number < len(self.items):
            item = self.items[number]
            self.start(item)
            action = None
            while action is None:
                cv2.imshow(window, self.draw(number))
                action = self.key(cv2.waitKey(20) & 0xFF)
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    action = "quit"
            if action == "quit":
                break
            if action == "back":
                number = max(0, number - 1)
                continue
            self.labels[item["key"]] = self.answer
            self.save(self.labels)
            number += 1
        cv2.destroyAllWindows()


def _items() -> list[dict]:
    """Every sampled frame. The key is <video>/<frame number>."""
    items = []
    for listing in sorted(FRAMES.glob("*/frames.json")):
        video = listing.parent.name
        for p in json.loads(listing.read_text()):
            name = f"{p['frame']:07d}"
            items.append({**p, "video": video, "key": f"{video}/{name}",
                          "path": listing.parent / f"{name}.jpg"})
    return items


def _labels() -> dict[str, list | None]:
    path = FRAMES / "labels.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _save_labels(labels: dict) -> None:
    temporary = FRAMES / "labels.tmp"
    temporary.write_text(json.dumps(labels))
    temporary.replace(FRAMES / "labels.json")


def label() -> None:
    items = _items()
    if not items:
        raise SystemExit("No frames yet. Run the sample step first.")
    random.Random(0).shuffle(items)         # so stopping early still covers every match
    labels = _labels()
    Labeller(items, labels, _save_labels).run()
    done = [labels[i["key"]] for i in items if i["key"] in labels]
    print(f"{len(done)} of {len(items)} frames labelled: {sum(bool(d) for d in done)} with a ball, "
          f"{sum(d == [] for d in done)} without, {sum(d is None for d in done)} skipped")


# --- build ------------------------------------------------------------------

def cut_tile(image: np.ndarray, boxes, centre, size: int):
    """A square tile around centre, kept inside the image, and YOLO label lines for it."""
    h, w = image.shape[:2]
    size = min(size, h, w)
    x = int(np.clip(centre[0] - size / 2, 0, w - size))
    y = int(np.clip(centre[1] - size / 2, 0, h - size))
    lines = []
    for x1, y1, x2, y2 in boxes:
        a, b = np.clip([x1 - x, x2 - x], 0, size), np.clip([y1 - y, y2 - y], 0, size)
        if (a[1] - a[0]) * (b[1] - b[0]) < 0.5 * (x2 - x1) * (y2 - y1):
            continue                    # mostly outside this tile
        lines.append("0 " + " ".join(f"{v / size:.6f}" for v in
                                     (a.mean(), b.mean(), a[1] - a[0], b[1] - b[0])))
    return image[y:y + size, x:x + size], lines


def _tile_centres(item, boxes, shape, size, rng):
    """Where to cut: twice around each ball, once around a wrong guess, once anywhere."""
    h, w = shape
    for x1, y1, x2, y2 in boxes:
        for _ in range(2):
            yield ((x1 + x2) / 2 + rng.uniform(-0.4, 0.4) * size,
                   (y1 + y2) / 2 + rng.uniform(-0.4, 0.4) * size)
    centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    wrong = [g for g in item["guesses"] if all(
        np.hypot((g[0] + g[2]) / 2 - x, (g[1] + g[3]) / 2 - y) > 0.01 * w for x, y in centres)]
    if wrong:
        yield (wrong[0][0] + wrong[0][2]) / 2, (wrong[0][1] + wrong[0][3]) / 2
    yield rng.uniform(0, w), rng.uniform(0.2 * h, h)


def _add_roboflow(rng) -> None:
    """Splits by source clip. Roboflow's own split has the same clips on both sides."""
    clips = defaultdict(list)
    for path in sorted(ROBOFLOW.glob("*/images/*")):
        clip = re.split(r"_mp4", path.name)[0]
        if clip not in ROBOFLOW_EXCLUDED:
            clips[clip].append(path)
    if len(clips) <= ROBOFLOW_VALIDATION:
        raise SystemExit(f"Expected the Roboflow ball dataset in {ROBOFLOW}")
    held_out = set(rng.sample(sorted(clips), ROBOFLOW_VALIDATION))
    for clip, paths in clips.items():
        split = "val" if clip in held_out else "train"
        text = {p: (p.parents[1] / "labels" / f"{p.stem}.txt") for p in paths}
        with_ball = [p for p in paths if text[p].exists() and text[p].read_text().strip()]
        empty = sorted(set(paths) - set(with_ball))
        # Three quarters of the images have no ball. One per ball image is plenty.
        for p in with_ball + rng.sample(empty, min(len(empty), len(with_ball))):
            shutil.copy(p, DATASET / split / "images" / p.name)
            target = DATASET / split / "labels" / f"{p.stem}.txt"
            target.write_text(text[p].read_text() if text[p].exists() else "")


def build() -> None:
    labels, items = _labels(), _items()
    ready = [i for i in items if labels.get(i["key"]) is not None]
    if not ready:
        raise SystemExit("Nothing labelled yet. Run the label step first.")
    if DATASET.exists():
        shutil.rmtree(DATASET)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (DATASET / split / kind).mkdir(parents=True)
    rng = random.Random(0)
    _add_roboflow(rng)

    ends = {v: max(i["time"] for i in items if i["video"] == v) for v in {i["video"] for i in items}}
    for item in ready:
        split = "val" if item["time"] > (1 - VALIDATION_SHARE) * ends[item["video"]] else "train"
        image, boxes = cv2.imread(str(item["path"])), labels[item["key"]]
        # Trained at 1280, a tile half the frame's width shows the ball exactly as large as
        # a whole frame scaled to 2560. The new weights must be run at that size.
        size = image.shape[1] // 2
        for n, centre in enumerate(_tile_centres(item, boxes, image.shape[:2], size, rng)):
            tile, lines = cut_tile(image, boxes, centre, size)
            name = f"own_{item['video']}_{item['frame']:07d}_{n}"
            cv2.imwrite(str(DATASET / split / "images" / f"{name}.jpg"), tile,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            (DATASET / split / "labels" / f"{name}.txt").write_text("\n".join(lines))

    (DATASET / "data.yaml").write_text(
        f"path: {DATASET.resolve().as_posix()}\ntrain: train/images\nval: val/images\n"
        "nc: 1\nnames: ['ball']\n")
    for split in ("train", "val"):
        files = list((DATASET / split / "labels").glob("*.txt"))
        own = [f for f in files if f.name.startswith("own_")]
        print(f"{split}: {len(files)} images, {sum(f.stat().st_size > 0 for f in files)} with a ball; "
              f"{len(own)} are from your matches")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    s = steps.add_parser("sample", help="pick frames from match videos")
    s.add_argument("videos", nargs="+", type=Path)
    s.add_argument("--count", type=int, default=300, help="frames per video")
    steps.add_parser("label", help="confirm or correct the ball in each frame")
    steps.add_parser("build", help="make the training set")
    args = parser.parse_args()
    if args.step == "sample":
        sample(args.videos, args.count)
    elif args.step == "label":
        label()
    else:
        build()


if __name__ == "__main__":
    main()
