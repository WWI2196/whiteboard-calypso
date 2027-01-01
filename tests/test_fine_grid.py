"""Distant fine writing with subpixel reference data, colour and navigation."""

import cv2
import numpy as np
import pytest

from calypso.enhance import Cleaner, scan_grid
from calypso.overlay import frame_board, reading_lines, reading_strip, step_line
from calypso.quality import measure


def samples():
    # Render well above sensor resolution, including fractional pixel coverage.
    for i, text in enumerate(("fine 618 zero", "open 805 nm", "a e 3 6 g 8", "Thin 8.9 x")):
        for blur in (0.68, 0.85, 1.05):
            for size in (0.22, 0.29, 0.36):
                ink = np.zeros((400, 920), np.uint8)
                cv2.putText(ink, text, (155, 308), i % 2 * 2, 4 * size, 255, 2, cv2.LINE_AA)
                page = np.full_like(ink, 105)
                cv2.putText(page, "ABC", (200, 130), 0, 4, 15, 12)
                data = cv2.resize(page - ink * (13 / 255), (230, 100), interpolation=cv2.INTER_AREA)
                data = cv2.GaussianBlur(data, (0, 0), blur)
                data += np.random.default_rng(221 + i).normal(0, 0.20, data.shape)
                yield cv2.cvtColor(np.float32(data), cv2.COLOR_GRAY2BGR), ink


def uneven_samples():
    for i, text in enumerate(("B2 | 6.02", "jigs 369", "B% C=4", "narrow 17")):
        for blur in (0.62, 0.9, 1.11):
            for size in (0.21, 0.26, 0.3, 0.4):
                ink = np.zeros((800, 1220), np.uint8)
                cv2.putText(ink, text, (185, 545), 3, 4 * size, 255, 2, cv2.LINE_AA)
                page = np.tile(np.linspace(98, 150, 1220, dtype=np.uint8), (800, 1))
                cv2.putText(page, "Marker", (233, 194), 0, 5, 33, 12)
                data = cv2.resize(page - ink * (14 / 255), (305, 200), interpolation=cv2.INTER_AREA)
                data = cv2.GaussianBlur(data, (0, 0), blur)
                data += np.random.default_rng(89 + i).normal(0, 0.28, data.shape)
                yield cv2.cvtColor(np.float32(data), cv2.COLOR_GRAY2BGR), ink


def small_font_samples():
    # Separate validation set with a different typeface, thinner strokes
    # and roughly the width of the board in the distant camera replay.
    for i, text in enumerate(("x=1/2", "uv 9.4", "fine pen", "372 Hz")):
        for blur in (0.63, 0.9, 1.07):
            ink = np.zeros((504, 1112), np.uint8)
            cv2.putText(
                ink, text, (135, 341), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1.5, 255, 2, cv2.LINE_AA
            )
            page = np.full_like(ink, 113)
            cv2.putText(page, "A", (420, 144), 0, 4, 15, 12)
            data = cv2.resize(page - ink * (12 / 255), (278, 126), interpolation=cv2.INTER_AREA)
            data = cv2.GaussianBlur(data, (0, 0), blur)
            data += np.random.default_rng(731 + i).normal(0, 0.24, data.shape)
            yield cv2.cvtColor(np.float32(data), cv2.COLOR_GRAY2BGR), ink


@pytest.mark.parametrize(
    "cases, contrast", [(samples, 183), (uneven_samples, 174), (small_font_samples, 187)]
)
def test_fractional_coverage_preserves_cores_and_opens_gaps(cases, contrast):
    cleaner = Cleaner("scan")
    scores = []
    for image, ink in cases():
        native = image.shape[1::-1]
        w, h = native
        cleaner.quality = measure(image, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        base = cleaner.scan_small(image, native)
        refined = cleaner.scan_small(image, native, output_size=scan_grid(native, ink.shape[::-1]))
        gaps = (ink < 5) & (cv2.dilate(ink, np.ones((9, 9), np.uint8)) > 180)
        pair = []
        for scan in (base, refined):
            out = cv2.resize(scan[:, :, 0], ink.shape[::-1], interpolation=cv2.INTER_CUBIC)
            core = out[ink > 180]
            pair.append(
                ((core < 170).mean(), (out[gaps] < 170).mean(), out[gaps].mean() - core.mean())
            )
            assert (out[2 * h : 2 * h + 20] < 220).mean() < 0.001
        scores.append(pair)
    before, after = np.mean(scores, axis=0)
    assert after[0] > 0.90 and after[0] > before[0] - 0.01
    assert after[1] < before[1] - 0.01
    assert after[2] > before[2] + 4 and after[2] > contrast


def test_excluded_strokes_and_colour_keep_the_original_interpolation():
    page, _ = next(samples())
    page[48:50, 30:165] = (99, 25, 19)
    cleaner = Cleaner("scan")
    cleaner.quality = measure(page, np.float32([[0, 0], [230, 0], [230, 100], [0, 100]]))
    for mask in (None, np.ones(page.shape[:2], bool)):
        normal = cleaner.scan_small(page, (230, 100), mask)
        baseline = cv2.resize(normal, (460, 200), interpolation=cv2.INTER_CUBIC)
        fine = cleaner.scan_small(page, (230, 100), mask, output_size=(460, 200))
        assert np.array_equal(fine[:112], baseline[:112])
        assert int(fine[97, 100, 0]) - int(fine[97, 100, 2]) > 100
        assert np.array_equal(fine, baseline) == (mask is not None)


@pytest.mark.parametrize("dark", [True, False])
def test_line_navigation_separates_columns_and_wraps(dark):
    page = np.full((360, 600, 3), 255, np.uint8)
    for pos, text in (((60, 70), "Start"), ((40, 230), "left"), ((380, 236), "right")):
        cv2.putText(page, text, pos, 0, 0.78, (44,) * 3, 2, cv2.LINE_AA)
    image = frame_board(255 - page if dark else page)
    assert len(reading_lines(image)) == 3
    first = step_line(image, (0.75, 0.65), 1)
    assert first[1] < 0.25 and step_line(image, first, -1)[0] > 0.6
    assert step_line(image, first, 1)[0] < 0.3
    assert step_line(page * 0, first, 1) == first
    assert reading_strip(image, first, 2.0)[0].shape[1] == image.shape[1]
