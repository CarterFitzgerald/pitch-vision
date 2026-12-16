import numpy as np

from src.pitch.mapper import PitchMapper, project
from src.pitch.template import KEYPOINTS, LENGTH, WIDTH
from tests.helpers import SIZE, camera, draw_pitch

SPOTS = np.array([(52.5, 34), (40, 10), (65, 55), (52.5, 60)])


def keypoints_for(h, shift=0.0):
    points = project(h, KEYPOINTS + [shift, 0])
    seen = (points > 0).all(axis=1) & (points < SIZE).all(axis=1)
    return np.c_[points, seen.astype(float)]


def test_keypoints_are_symmetric():
    flip = [24, 25, 26, 27, 28, 29, 22, 23, 21, 17, 18, 19, 20, 13, 14, 15, 16,
            9, 10, 11, 12, 8, 6, 7, 0, 1, 2, 3, 4, 5, 31, 30]
    assert KEYPOINTS.shape == (32, 2)
    np.testing.assert_allclose(KEYPOINTS[flip], np.c_[LENGTH - KEYPOINTS[:, 0], KEYPOINTS[:, 1]])
    assert KEYPOINTS[:, 1].max() == WIDTH


def test_corrects_a_bad_first_guess():
    h = camera()
    mapper = PitchMapper(lambda _: keypoints_for(h, shift=5.0), SIZE)
    assert mapper.update(draw_pitch(h))
    error = np.linalg.norm(mapper.to_pitch(project(h, SPOTS)) - SPOTS, axis=1)
    assert error.max() < 0.5


def test_follows_a_pan_without_asking_the_model_again():
    calls = []

    def keypoints(_):
        calls.append(1)
        return keypoints_for(camera())

    mapper = PitchMapper(keypoints, SIZE)
    for pan in np.arange(0, 3, 0.3):
        h = camera(pan)
        mapper.update(draw_pitch(h))
    error = np.linalg.norm(mapper.to_pitch(project(h, SPOTS)) - SPOTS, axis=1)
    assert error.max() < 0.5
    assert len(calls) == 1


def test_no_pitch_gives_nan():
    mapper = PitchMapper(lambda _: None, SIZE)
    assert not mapper.update(np.zeros((SIZE[1], SIZE[0], 3), np.uint8))
    assert np.isnan(mapper.to_pitch([(100, 100)])).all()
