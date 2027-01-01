"""Shape, colour and live updates of the VR preset without markers."""

import cv2
import numpy as np
import pytest

from calypso.enhance import Cleaner
from calypso.pipeline import Pipeline
from calypso.quality import measure
from scenes import camera_corners, corner_error, render
from scenes import load_strong as load


@pytest.mark.parametrize("small", [False, True])
def test_adjacent_dark_lines_keep_their_gap_and_pigments(small):
    # Closely spaced pen lines and faded colour on an uneven, warm board.
    page = np.full((300, 460, 3), [163, 188, 203], np.float32)
    page *= np.linspace(0.84, 1.12, 460)[None, :, None]
    for x in [60, 65, 126, 133]:
        page[51:129, x] *= 0.27
    page[104:107, 230:390] *= [0.96, 0.51, 0.28]
    page[173:175, 52:211] *= [0.36, 0.47, 0.95]
    page[185:189, 52:211] *= [0.27, 0.9, 0.92]
    cv2.rectangle(page, (246, 174), (372, 247), (36, 37, 39), 2)
    cv2.line(page, (246, 174), (372, 247), (36, 37, 39), 1, cv2.LINE_AA)
    page = cv2.GaussianBlur(page, (0, 0), 0.91)
    page += np.random.default_rng(54).normal(0, 0.5, page.shape)
    page = np.uint8(page)
    cleaner = Cleaner("scan")
    cleaner.quality = measure(page, np.float32([[0, 0], [460, 0], [460, 300], [0, 300]]))
    if small:
        large = cleaner.scan_small(page, (460, 300), output_size=(920, 600))
        result = cv2.resize(large, (460, 300), interpolation=cv2.INTER_AREA)
    else:
        result = cleaner(page)
    assert result[60:105, 60].mean() < 40
    assert result[60:105, 62:64].mean() > 225
    assert result[267:].mean() > 253
    blue, red, yellow = result[105, 254], result[173, 115], result[186, 115]
    assert blue[0] > 170 and blue[2] < 90
    assert red[0] < 90 and red[2] > 170
    assert yellow[0] < 90 and min(yellow[1:]) > 170


@pytest.mark.parametrize("yaw", [30, 45])
def test_vr_finds_board_and_updates_after_a_crossing(yaw):
    settings = load("vr")
    settings.output.long_side = 840
    pipe = Pipeline(settings)
    size = (960, 540)
    q = camera_corners(yaw, pitch_deg=4, distance_cm=205, size=size, f=700)
    clear = render(q, size=size, markers=False, noise=1, glare=True).frame
    for i in range(10):
        r = pipe.process(clear, now=i / 10)
    assert corner_error(r.corners, q) < 3
    before = r.board_view.copy()
    assert np.median(before) > 245 and np.ptp(before, axis=2).max() > 100
    for i, x in enumerate(range(250, 730, 20)):
        f = clear.copy()
        cv2.ellipse(f, (x, 360), (65, 235), 0, 0, 360, (55, 62, 68), -1)
        r = pipe.process(f, now=1 + i / 10)
        assert corner_error(r.corners, q) < 3
        assert cv2.absdiff(before, r.board_view).mean() < 3
    # A real change must reach the viewer after the foreground clears.
    changed = clear.copy()
    centre = tuple(np.int32(q.mean(axis=0) + [0, 80]))
    cv2.circle(changed, centre, 10, (12, 24, 178), -1)
    for i in range(42):
        r = pipe.process(changed, now=4 + i / 10)
    assert pipe.tracker.locks == 1
    b, g, red = cv2.split(r.board_view)
    assert np.count_nonzero((red > 130) & (g < 85) & (b < 85)) > 150


def test_low_contrast_foreground_cannot_leave_colour_on_board():
    from calypso.occlusion import StableBoard

    # The upper part of the person differs very little in luminance
    # from the dim board. Cleaning amplifies that subtle hue shift.
    board = np.full((400, 640, 3), (124, 133, 139), np.uint8)
    white = np.full_like(board, 255)
    stable = StableBoard()
    for i in range(10):
        stable.update(white, board, now=i / 8)
    for i in range(40):
        x = min(420, 138 + i * 24)
        raw, cleaned = board.copy(), white.copy()
        for image, shirt, head in [
            (raw, (58, 59, 55), (95, 120, 145)),
            (cleaned, (40, 40, 40), (0, 140, 246)),
        ]:
            cv2.rectangle(image, (x - 85, 190), (x + 85, 399), shirt, -1)
            cv2.circle(image, (x, 135), 72, head, -1)
        # A separate coloured stroke should still appear while they stand there.
        raw[80:85, 35:135] = (200, 55, 45)
        cleaned[80:85, 35:135] = (255, 0, 0)
        kept = stable.update(cleaned, raw, now=(i + 10) / 8)
        assert np.all(kept[:, 140:] == 255)
    assert np.array_equal(kept[82, 76], [255, 0, 0])
