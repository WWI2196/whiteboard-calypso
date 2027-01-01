"""Deblurring of a board that covers few camera pixels, such as an A4 sheet at 1.5 m."""

import cv2
import numpy as np

from calypso.enhance import deblur, native_size
from scenes import QUAD_30

SIZE, NATIVE = (1600, 1128), (320, 226)


def _camera_view(sharp, rng, frames=8):
    """Return an averaged camera picture of a board at NATIVE size, with optical blur and noise."""
    small = cv2.resize(sharp, NATIVE, interpolation=cv2.INTER_AREA).astype(np.float32)
    blurred = cv2.GaussianBlur(small, (0, 0), 1.2)
    noisy = np.mean([blurred + rng.normal(0, 4, blurred.shape) for _ in range(frames)], axis=0)
    return cv2.resize(np.clip(noisy, 0, 255).astype(np.uint8), SIZE, interpolation=cv2.INTER_CUBIC)


def test_deblur_brings_small_writing_closer_to_the_truth():
    sharp = np.full((SIZE[1], SIZE[0], 3), 235, np.uint8)
    for i, word in enumerate(["hello this is", "a test paper"]):
        cv2.putText(
            sharp,
            word,
            (120, 400 + 260 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            4.0,
            (40, 40, 40),
            14,
            cv2.LINE_AA,
        )
    ideal = cv2.resize(
        cv2.resize(sharp, NATIVE, interpolation=cv2.INTER_AREA), SIZE, interpolation=cv2.INTER_CUBIC
    )
    seen = _camera_view(sharp, np.random.default_rng(0))
    near_ink = cv2.dilate(np.uint8(sharp[:, :, 0] < 128), np.ones((41, 41), np.uint8)) > 0

    def err(img):
        return float(cv2.absdiff(img, ideal)[near_ink].mean())

    assert err(deblur(seen, NATIVE)) < 0.8 * err(seen)


def test_deblur_only_for_a_board_the_camera_sees_small():
    assert native_size(QUAD_30, SIZE) is None  # ~1000 px wide: not limited
    small = np.float32([[850, 580], [1150, 575], [1160, 770], [845, 780]])
    w, h = native_size(small, SIZE)
    assert 300 <= w <= 320 and abs(w / h - SIZE[0] / SIZE[1]) < 0.02
