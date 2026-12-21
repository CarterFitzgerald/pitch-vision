"""Jersey colour measurement."""

import cv2
import numpy as np

TORSO = (0.18, 0.50)         # top and bottom of the shirt, as fractions of box height
TORSO_X = (0.25, 0.75)
DARKEST = 0.7                # share of shirt pixels used, darkest first


def jersey_colour(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    """
    Median Lab colour of the shirt, or NaN if it can't be measured.

    Grass is identified by comparison with the strip around the player's feet,
    not by "is it green", so green shirts are not mistaken for grass. The brightest
    pixels are left out because on small players a white number washes out the shirt.
    """
    unknown = np.full(3, np.nan)
    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = y2 - y1, x2 - x1
    fh, fw = frame.shape[:2]
    if h < 20 or w < 8:
        return unknown
    crop = frame[max(0, y1 + int(h * TORSO[0])):y1 + int(h * TORSO[1]),
                 max(0, x1 + int(w * TORSO_X[0])):x1 + int(w * TORSO_X[1])]
    if crop.size < 60:
        return unknown
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)

    ground = frame[max(0, y2 - h // 8):min(fh, y2 + h // 8),
                   max(0, x1 - w // 2):min(fw, x2 + w // 2)]
    if ground.size:
        grass = np.median(cv2.cvtColor(ground, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)
        shirt = lab[np.linalg.norm(lab - grass, axis=1) > 25]
        if len(shirt) >= 15:
            lab = shirt
    lab = lab[lab[:, 0] <= np.quantile(lab[:, 0], DARKEST)]
    return np.median(lab, axis=0)
