"""Contrast of fine strokes and the reading strip."""

import cv2
import numpy as np
import pytest

from calypso.enhance import Cleaner, _separate_strokes
from calypso.overlay import frame_board, reading_strip
from calypso.quality import measure


def test_signed_curvature_follows_strokes_without_creating_ink():
    gray = np.full((40, 60), 105, np.float32)
    gray[:, 22:24] = gray[:, 26:28] = 99
    ink = np.zeros_like(gray, np.uint8)
    ink[:, 22:28] = 130
    refined = _separate_strokes(gray, ink, 0.3)
    assert refined[20, 23] > 130 > refined[20, 24]
    assert not refined[ink == 0].any()
    assert np.array_equal(_separate_strokes(gray.T, ink.T, 0.3), refined.T)


def test_small_pen_separation_in_dim_light():
    scores = []
    for size in (0.21, 0.27, 0.34, 0.40):
        for blur in (0.75, 0.94, 1.07):
            truth = np.zeros((180, 320), np.uint8)
            cv2.putText(truth, "frame 618 / zero", (48, 115), 0, size, 255, 1, cv2.LINE_AA)
            paper = np.full_like(truth, 118)
            cv2.putText(paper, "ABC", (110, 42), 0, 1, 16, 4)
            gray = cv2.GaussianBlur(paper - truth * (7 / 255), (0, 0), blur)
            gray += np.random.default_rng(1).normal(0, 0.24, gray.shape)
            image = cv2.cvtColor(gray.astype(np.float32), cv2.COLOR_GRAY2BGR)
            scan = Cleaner("scan")
            scan.quality = measure(image, np.float32([[0, 0], [320, 0], [320, 180], [0, 180]]))
            result = scan.scan_small(image, (320, 180))[:, :, 0]
            gaps = (truth < 30) & (cv2.dilate(truth, np.ones((3, 3), np.uint8)) > 170)
            ink = result[truth > 155]
            scores.append(((ink < 170).mean(), result[gaps].mean() - ink.mean()))
    recovered, contrast = np.mean(scores, axis=0)
    assert recovered > 0.9 and contrast > 167


@pytest.mark.parametrize("dark", [False, True])
def test_local_reading_strip_selects_fine_line_and_leaves_saved_board_alone(dark):
    board = np.full((480, 720, 3), 255, np.uint8)
    cv2.putText(board, "Marker", (120, 120), 0, 2, (45,) * 3, 6)
    cv2.putText(board, "fine writing", (380, 380), 0, 0.6, (24,) * 3, 1, cv2.LINE_AA)
    image = frame_board(255 - board if dark else board)
    before = image.copy()
    out, (x, y), (w, h) = reading_strip(image)
    assert 0.48 < x < 0.78 and 0.72 < y < 0.83
    assert out.shape[1] == w and out.shape[0] > h
    assert np.ptp(out[h + 5 :, w // 2 - 80 : w // 2 + 80]) > 90
    assert np.array_equal(before, image)


def test_blank_strip_and_selection_at_edge():
    img = np.full((40, 120, 3), 255, np.uint8)
    assert reading_strip(img)[1] == (0.5, 0.5)
    img[-2:, -2:] = 0
    out, _, (_, h) = reading_strip(img, (1, 1))
    assert out[h + 5 :].min() == 0


@pytest.mark.parametrize("lose_outline", [False, True])
def test_full_cover_cannot_switch_to_unrelated_rectangle(monkeypatch, lose_outline):
    from calypso.detect import Detection
    from calypso.pipeline import Pipeline
    from scenes import load_strong as load

    settings = load("no-markers")
    settings.output.long_side = 480
    settings.track.hold_frames = 5
    p = Pipeline(settings)
    q = np.float32([[40, 55], [340, 55], [340, 245], [40, 245]])
    other = q + np.float32([395, 80])
    blank = np.full((400, 800, 3), 48, np.uint8)
    page = np.full((190, 300, 3), 181, np.uint8)
    cv2.putText(page, "Camera", (24, 65), 0, 1.3, (15,) * 3, 4)
    cv2.putText(page, "809", (165, 142), 0, 1.2, (20,) * 3, 3)
    clear = blank.copy()
    clear[55:245, 40:340] = page
    candidate = Detection(q, "edges", score=0.97)
    monkeypatch.setattr(p.finder, "find", lambda f, prior: candidate)
    for i in range(8):
        p.process(clear, now=i / 8)
    saved = p.stable.board.copy()
    if lose_outline:
        candidate = None
        for i in range(7):
            p.process(blank, now=1 + i / 8)
        assert p.tracker.corners is None
    covered = blank.copy()
    covered[135:325, 435:735] = 165
    cv2.putText(covered, "Other", (460, 257), 0, 1.5, (70,) * 3, 3)
    candidate = Detection(other, "edges", score=0.95)
    for i in range(95):
        r = p.process(covered, now=2 + i / 8)
        assert r.status in ("occluded", "lost")
        assert p.tracker.locks == 1
        assert np.array_equal(saved, r.board_view)
    # The same physical shift is valid as soon as the writing matches.
    covered[135:325, 435:735] = page
    for i in range(3):
        r = p.process(covered, now=15 + i / 8)
    assert p.tracker.locks == 2
    assert np.allclose(r.corners, other)


def test_visible_history_removes_one_sample_dropout_without_mixing_pigments():
    from calypso.enhance import StrokeHistory

    history = StrokeHistory()
    q = np.float32([[0, 0], [130, 0], [130, 100], [0, 100]])
    page = np.full((100, 130, 3), 255, np.uint8)
    ink = page.copy()
    ink[40:43, 25:106] = [230, 42, 10]
    history.update(ink, q)
    history.update(ink, q)
    assert np.array_equal(history.update(page, q), ink)
    assert np.array_equal(history.update(page, q), page)
    history.update(ink, q)
    history.update(ink, q)
    history.exclude(np.indices(page.shape[:2])[1] < 70)
    changed = page.copy()
    changed[40:43, 25:55] = [13, 120, 180]
    result = history.update(changed, q)
    assert np.array_equal(result[:, :70], changed[:, :70])
    assert np.array_equal(result[:, 70:], ink[:, 70:])
    assert np.array_equal(history.update(page, q + 6), page)


def test_temporal_filter_cannot_create_new_hues():
    from calypso.enhance import StrokeHistory

    q = np.float32([[0, 0], [40, 0], [40, 35], [0, 35]])
    history = StrokeHistory()
    for pigment in ([20, 240, 180], [120, 10, 233], [210, 195, 50]):
        out = history.update(np.full((35, 40, 3), pigment, np.uint8), q)
    assert np.all(out == [20, 240, 180])


def test_uncertain_lens_after_cropping_keeps_the_sheet_in_landscape():
    from calypso.geometry import board_pose, camera_matrix
    from calypso.track import ShapeLock

    q = np.float32([[265, 202], [537, 146], [632, 314], [328, 379]])
    resolution = (960, 540)
    w, h = ShapeLock().update(q, 1, resolution)
    assert 1.35 < w / h < 1.6
    assert board_pose(q, resolution).source == "assumed"
    measured = board_pose(q, resolution, camera_matrix(3128, resolution))
    assert measured.source == "calibrated" and measured.focal == 3128
