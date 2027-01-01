"""The scan look preserves colour at both camera scales."""

import cv2
import numpy as np
import pytest

from calypso.enhance import Cleaner
from calypso.history import History

# OpenCV hues, including yellow, cyan and violet. The lighting is warm
# and changes across the paper. No hue names are supplied to the scanner.
HUES = np.array([0, 14, 30, 60, 90, 110, 135, 157], np.uint8)


def chart(size, opacity, width, noise=0.6):
    w, h = size
    paper = np.full((h, w, 3), [165, 192, 222], np.float32)
    paper *= np.linspace(0.83, 1, w)[None, :, None]
    hsv = np.column_stack((HUES, np.full_like(HUES, 235), np.full_like(HUES, 250)))
    ink = cv2.cvtColor(hsv[None], cv2.COLOR_HSV2BGR)[0]
    sample = []
    for i, pigment in enumerate(ink):
        y = (i + 1) * h // 10
        sample.append(y)
        paper[y : y + width, w // 6 : 2 * w // 3] *= 1 - opacity * (1 - pigment / 255.0)
    paper[9 * h // 10 : 9 * h // 10 + width, w // 6 : 2 * w // 3] *= 0.25
    paper = cv2.GaussianBlur(paper, (0, 0), 0.65)
    paper += np.random.default_rng(42).normal(0, noise, paper.shape)
    return np.uint8(paper + 0.5), np.array(sample) + width // 2


@pytest.mark.parametrize(
    "small,width,opacity",
    [
        (True, 1, 0.12),
        (True, 2, 0.12),
        (True, 4, 0.8),
        (False, 1, 0.12),
        (False, 3, 0.12),
        (False, 9, 0.8),
    ],
)
def test_marker_hues_survive_warm_light(small, width, opacity):
    size = (320, 210) if small else (960, 600)
    frame, rows = chart(size, opacity, width)
    scan = Cleaner("scan")
    out = scan.scan_small(frame, size) if small else scan(frame)
    sample = np.uint8(np.median(out[rows, size[0] // 4 : size[0] // 2], axis=1))
    hue = cv2.cvtColor(sample[None], cv2.COLOR_BGR2HSV)[0, :, 0]
    error = np.abs(hue.astype(int) - HUES)
    assert np.all(np.ptp(sample, axis=1) >= 70), sample
    assert np.all(np.minimum(error, 180 - error) <= 7), hue
    neutral = out[9 * size[1] // 10 + width // 2, size[0] // 4 : size[0] // 2]
    assert np.median(np.ptp(neutral, axis=1)) < 10
    assert np.median(neutral) < 60
    assert (out[:, -size[0] // 5 :].min(axis=2) < 210).mean() < 0.002


def test_history_preserves_one_pixel_colour():
    image = np.full((160, 320, 3), 255, np.uint8)
    image[80, 20:300] = (0, 0, 245)
    hist = History()
    hist.add(image)
    red = hist.image(0)[80, 27:294]
    assert np.median(red[:, 2].astype(float) - red[:, 1]) > 180


@pytest.mark.parametrize("small", [True, False])
def test_coloured_marker_fills_do_not_turn_white_in_the_middle(small):
    w, h = (320, 220) if small else (1100, 720)
    paper = np.full((h, w, 3), (155, 189, 215), np.uint8)
    cv2.circle(paper, (w // 2, h // 2), h // 15, (38, 43, 181), -1)
    scan = Cleaner("scan")
    out = scan.scan_small(paper, (w, h)) if small else scan(paper)
    b, g, r = out[h // 2, w // 2]
    assert r > 140 and max(b, g) < 75


def test_overlay_keeps_grey_paper_neutral_and_caption_off_the_board():
    from calypso.overlay import board_caption, draw_camera
    from calypso.pipeline import FrameResult

    image = np.full((480, 720, 3), 179, np.uint8)
    q = np.float32([[53, 72], [662, 72], [650, 418], [61, 418]])
    shown = draw_camera(image, FrameResult(status="tracking", corners=q), {"clean": "scan"})
    assert np.ptp(shown[245, 365]) == 0
    with_caption = board_caption(image, "Last clear board")
    assert np.array_equal(with_caption[:480], image)
    assert with_caption.shape[0] > 480


@pytest.mark.parametrize("noise", [5, 10, 16])
def test_distant_blank_board_does_not_acquire_coloured_speckles(noise):
    grain = np.random.default_rng(4).normal(0, noise, (210, 320, 3))
    frame = np.uint8(180 + grain)
    out = Cleaner("scan").scan_small(frame, (320, 210))
    assert (out.min(axis=2) < 190).mean() < 0.001
