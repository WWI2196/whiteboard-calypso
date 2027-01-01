"""Continuity of distant ink, people in front and unreliable board edges."""

import cv2
import numpy as np
import pytest

from calypso.detect import Detection
from calypso.enhance import Cleaner
from calypso.occlusion import StableBoard
from calypso.pipeline import Pipeline
from scenes import load_strong as load


def test_fine_pen_with_open_loops():
    # One camera pixel strokes mixed with thick marker and weak sensor noise.
    ink = np.zeros((210, 310), np.uint8)
    cv2.putText(ink, "Hello 809", (45, 140), 0, 0.42, 255, 1, cv2.LINE_AA)
    bg = np.full(ink.shape, 174, np.uint8)
    cv2.putText(bg, "Test", (45, 80), 0, 1, 40, 3)
    gray = cv2.GaussianBlur(bg - ink * (11.0 / 255), (0, 0), 0.95)
    gray += np.random.default_rng(17).normal(0, 0.5, gray.shape)
    b = cv2.cvtColor(np.uint8(gray), cv2.COLOR_GRAY2BGR)
    out = Cleaner("scan").scan_small(b, b.shape[1::-1])
    assert (out[ink > 160, 0] < 170).mean() > 0.72
    gaps = (ink < 10) & (cv2.dilate(ink, np.ones((3, 3), np.uint8)) > 200)
    assert (out[gaps, 0] > 160).mean() > 0.6
    assert (out[160:, :, 0] < 210).mean() < 0.002


def test_steady_writing_survives_border_noise_and_brief_detector_losses(monkeypatch):
    s = load("no-markers")
    s.output.long_side = 640
    pipe = Pipeline(s)
    q = np.float32([[120, 80], [420, 80], [420, 280], [120, 280]])
    f = np.full((360, 640, 3), 65, np.uint8)
    f[80:281, 120:421] = 195
    cv2.putText(f, "Hello 123", (140, 155), 0, 1.2, (30, 30, 30), 3)
    monkeypatch.setattr(pipe.finder, "find", lambda f, prior: det)
    for i in range(25):
        noisy = q + np.float32([[7, 6], [-8, 5], [-4, -5], [4, -6]])
        det = Detection(q if i < 5 else noisy, "edges", score=1)
        if i >= 5 and i % 3 == 0:
            det = None
        r = pipe.process(f, i / 8)
        if i >= 5:
            assert r.status == "tracking"
            assert np.max(np.abs(r.corners - q)) < 1


@pytest.mark.parametrize("jacket", [175, 242])
def test_light_clothing_never_erases_writing(jacket):
    raw = np.full((400, 640, 3), 212, np.uint8)
    cv2.putText(raw, "Board", (160, 290), 0, 2.0, (30, 30, 30), 5)
    sb = StableBoard()
    for i in range(65):
        frame = raw.copy()
        if i > 9:
            cv2.rectangle(frame, (135, 140), (410, 399), (jacket,) * 3, -1)
        kept = sb.update(frame, frame, now=i / 8)
    assert np.array_equal(kept, raw)


def test_irregular_foreground_cannot_start_a_board_lock(monkeypatch):
    s = load("no-markers")
    pipe = Pipeline(s)
    q = np.float32([[347, 618], [812, 486], [912, 944], [682, 1025]])
    # A tilted contour centred on a high-variance foreground with no paper.
    f = np.zeros((1080, 1920, 3), np.uint8)
    for k in range(340, 920, 50):
        cv2.rectangle(f, (k, 460), (k + 22, 1050), (74, 120, 177), -1)
    monkeypatch.setattr(pipe.finder, "find", lambda f, prior: Detection(q, "edges", score=0.9))
    for i in range(8):
        r = pipe.process(f, i / 30)
        assert r.board_view is None


def test_dim_sheet_with_little_brightness_contrast():
    from calypso.detect import find_board_edges
    from scenes import corner_error

    y, x = np.mgrid[:1080, :1920]
    wall = np.float32([63, 94, 117]) * (1.35 - x / 4500 - y / 6500)[:, :, None]
    q = np.int32([[1219, 408], [1493, 358], [1589, 529], [1289, 592]])
    cv2.fillPoly(wall, [q], (75, 88, 108))
    cv2.rectangle(wall, (99, 750), (810, 1080), (40, 41, 45), -1)
    f = np.uint8(cv2.GaussianBlur(wall, (0, 0), 1.6))
    cv2.putText(f, "Test", (1310, 465), 0, 0.6, (14, 15, 23), 2)
    found, _ = find_board_edges(f)
    assert corner_error(found, q) < 8


def test_walking_then_pausing_does_not_change_the_mapping_or_saved_ink():
    s = load("no-markers")
    s.output.long_side = 640
    pipe = Pipeline(s)
    base = np.full((400, 720, 3), (65, 78, 84), np.uint8)
    cv2.rectangle(base, (110, 64), (615, 336), (214, 219, 225), -1)
    cv2.putText(base, "Mixed 809", (150, 206), 0, 1.9, (44, 44, 44), 4)
    cv2.putText(base, "fine", (205, 255), 0, 0.7, (155, 165, 170), 1, cv2.LINE_AA)
    for i in range(15):
        r = pipe.process(base, i / 8)
    assert r.status == "tracking"
    corners, saved = r.corners.copy(), pipe.stable.board.copy()
    # Cross both borders, stop in the centre for longer than object_seconds.
    for i, x in enumerate([*range(55, 360, 24), *([360] * 48), *range(380, 720, 24)]):
        f = base.copy()
        cv2.ellipse(f, (x, 321), (89, 166), 0, 0, 360, (175, 177, 180), -1)
        cv2.circle(f, (x, 136), 43, (75, 110, 145), -1)
        r = pipe.process(f, 2 + i / 8)
        assert r.corners is not None
        assert np.linalg.norm(r.corners - corners, axis=1).max() < 3
        assert pipe.tracker.locks == 1
        assert cv2.absdiff(pipe.stable.board, saved).mean() < 1.0
    r = pipe.process(base, 15)
    assert r.status == "tracking" and r.person is None


def test_burst_retains_only_the_sheet_region_and_resets_on_move():
    pipe = Pipeline(load("no-markers"))
    f = np.full((1080, 1920, 3), 220, np.uint8)
    q = np.float32([[600, 300], [908, 300], [908, 510], [600, 510]])
    pipe.set_corners(q)
    for i in range(10):
        pipe.process(f, i / 30)
    assert len(pipe.sharp.frames) == 8
    assert sum(a.nbytes for a in pipe.sharp.frames) < f.nbytes
    assert all(not np.shares_memory(a, f) for a in pipe.sharp.frames)
    pipe.set_corners(q + [200, 160])
    pipe.process(f, 1)
    assert len(pipe.sharp.frames) == 1


def test_full_size_camera_preserves_faint_fine_pen_next_to_marker():
    ink = np.zeros((720, 1100), np.uint8)
    cv2.putText(ink, "North 37", (80, 300), 0, 1.25, 255, 1, cv2.LINE_AA)
    f = np.full_like(ink, 195)
    cv2.putText(f, "Marker", (100, 150), 0, 2, 30, 6)
    gray = cv2.GaussianBlur(f - ink * (10.0 / 255), (0, 0), 0.65)
    gray += np.random.default_rng(41).normal(0, 0.85, gray.shape)
    image = cv2.cvtColor(np.uint8(gray), cv2.COLOR_GRAY2BGR)
    out = Cleaner("scan")(image)
    assert (out[ink > 180, 0] < 165).mean() > 0.7
    assert (out[370:, :, 0] < 210).mean() < 0.001


def test_colour_refinement_repairs_a_slanted_side_near_marker_writing():
    from calypso.detect.edges import _refine_colour
    from scenes import corner_error

    f = np.full((420, 620, 3), (64, 95, 118), np.uint8)
    q = np.float32([[80, 134], [358, 77], [450, 250], [150, 311]])
    cv2.fillPoly(f, [q.astype(np.int32)], (75, 88, 108))
    cv2.putText(f, "Hello", (110, 148), 0, 0.6, (14, 15, 23), 2)
    f = cv2.GaussianBlur(f, (0, 0), 1.6)
    wrong = q + np.float32([[0, 8], [12, -38], [9, -3], [-2, -9]])
    refined = _refine_colour(f, wrong)
    assert corner_error(refined, q) < 4


def test_uncertain_lens_cannot_flip_a_small_sheet_between_portrait_and_landscape():
    from calypso.track import ShapeLock

    # Independent starts with the same distant sheet and noisy pale edges.
    samples = [
        [[1227.8, 422.1], [1498.8, 361.3], [1588.4, 529.1], [1288.6, 595.7]],
        [[1223.9, 417.3], [1495.2, 360.4], [1601.3, 526.5], [1290.8, 594.9]],
        [[1224.6, 422.1], [1500.1, 362.1], [1593.0, 528.9], [1290.7, 596.9]],
    ]
    ratios = []
    for corners in samples:
        q = np.float32(corners)
        shape = ShapeLock(1600)
        for _ in range(16):
            w, h = shape.update(q, 1, (1920, 1080))
        ratios.append(w / h)
        assert ShapeLock(1600, aspect=2.0).update(q, 1, (1920, 1080)) == (1600, 800)
    assert min(ratios) > 1.25 and max(ratios) / min(ratios) < 1.1
