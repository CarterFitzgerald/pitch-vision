import cv2
import numpy as np

from src.training import ball_data
from src.training.ball_data import VIEW, ZOOM, Labeller, cut_tile, locate_clip


def test_tile_keeps_the_ball_where_it_is():
    image = np.zeros((1080, 1920, 3), np.uint8)
    image[1060:1070, 1900:1910] = 255
    tile, lines = cut_tile(image, [(1900, 1060, 1910, 1070)], (1905, 1065), 960)
    assert tile.shape == (960, 960, 3)
    x, y, w, h = (float(v) * 960 for v in lines[0].split()[1:])
    np.testing.assert_allclose((w, h), (10, 10), atol=0.01)
    assert tile[int(y), int(x)].min() == 255


def test_tile_without_the_ball_has_no_label():
    image = np.zeros((1080, 1920, 3), np.uint8)
    assert cut_tile(image, [(1900, 1060, 1910, 1070)], (200, 200), 960)[1] == []


def views(times, seed=0):
    """Thumbnails of a slowly changing scene."""
    waves = np.random.default_rng(seed).normal(size=(6, 2304))
    t = np.asarray(times)[:, None]
    thumbs = sum(np.sin(t / (3 + 2 * k) + k) * w for k, w in enumerate(waves))
    thumbs -= thumbs.mean(axis=1, keepdims=True)
    return np.asarray(times), (thumbs / thumbs.std(axis=1, keepdims=True)).astype(np.float32)


def test_finds_where_a_clip_was_cut_from():
    video = views(np.arange(0, 600, 1.0))
    times, thumbs = views(np.arange(200.4, 260, 0.2))
    start, end = locate_clip(video, (times - 200.4, thumbs))
    assert abs(start - 200.4) < 0.5 and abs(end - 260) < 1


def test_clip_from_another_match_is_not_found():
    video = views(np.arange(0, 600, 1.0))
    assert locate_clip(video, views(np.arange(0, 60, 0.2), seed=1)) is None


def test_labelling_keys_and_mouse(tmp_path):
    path = tmp_path / "0000001.jpg"
    cv2.imwrite(str(path), np.full((1080, 1920, 3), 90, np.uint8))
    tool = Labeller([{}], {}, None)
    tool.start({"path": path, "guesses": [[100, 100, 110, 110, 0.9], [800, 500, 812, 512, 0.4]]})
    tool.draw(0)
    assert tool.key(ord(" ")) == "next" and tool.answer == [[100, 100, 110, 110]]
    tool.key(9)
    assert tool.key(ord(" ")) == "next" and tool.answer == [[800, 500, 812, 512]]
    assert tool.key(ord("n")) == "next" and tool.answer == []
    assert tool.key(ord("s")) == "next" and tool.answer is None

    # Click a new spot on the left, then drag a box round the middle of the close-up.
    tool.mouse(cv2.EVENT_LBUTTONDOWN, VIEW[0] // 2, VIEW[1] // 2, 0, None)
    assert tool.key(ord(" ")) is None               # nothing marked yet
    middle = VIEW[0] + ZOOM // 2
    tool.mouse(cv2.EVENT_LBUTTONDOWN, middle - 30, ZOOM // 2 - 30, 0, None)
    tool.mouse(cv2.EVENT_LBUTTONUP, middle + 30, ZOOM // 2 + 30, 0, None)
    tool.key(ord(" "))
    x1, y1, x2, y2 = tool.answer[0]
    np.testing.assert_allclose(((x1 + x2) / 2, (y1 + y2) / 2), (960, 540), atol=1)
    np.testing.assert_allclose((x2 - x1, y2 - y1), (10.56, 10.56), atol=0.1)


def test_roboflow_clips_stay_on_one_side(tmp_path, monkeypatch):
    import random
    source, out = tmp_path / "ball", tmp_path / "out"
    for split in ("train", "valid"):
        for kind in ("images", "labels"):
            (source / split / kind).mkdir(parents=True)
        for clip in range(6):
            for n in range(4):
                name = f"clip{clip}_0_mp4-{n}-{split}_jpg.rf.x"
                (source / split / "images" / f"{name}.jpg").write_bytes(b"x")
                (source / split / "labels" / f"{name}.txt").write_text("0 .5 .5 .1 .1" if n == 0 else "")
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (out / split / kind).mkdir(parents=True)
    monkeypatch.setattr(ball_data, "ROBOFLOW", source)
    monkeypatch.setattr(ball_data, "DATASET", out)
    ball_data._add_roboflow(random.Random(0))
    sides = [{p.name.split("_")[0] for p in (out / s / "images").iterdir()} for s in ("train", "val")]
    assert len(sides[1]) == 3 and not sides[0] & sides[1]
    assert len(list((out / "train" / "images").iterdir())) == 3 * 2 * 2    # one empty per ball
