"""Averaging of distant writing and partial covers with a stationary camera."""

import cv2
import numpy as np
import pytest

from calypso.enhance import SensorStack
from calypso.occlusion import StableBoard


def test_subpixel_drift_does_not_smear_faint_writing():
    # The edge tracker is locked, but the sensor image still drifts.
    q = np.float32([[20, 20], [329, 20], [329, 229], [20, 229]])
    paper = np.full((250, 350), 148, np.uint8)
    for x in (48, 211):
        cv2.putText(paper, "Test", (x, 87), 0, 1, 35, 3)
    cv2.putText(paper, "809", (105, 172), 0, 0.46, 131, 1, cv2.LINE_AA)
    ref = cv2.GaussianBlur(paper, (0, 0), 0.86)
    rng = np.random.default_rng(2)
    stack = SensorStack(8, tol=1, rolling=True)
    for i in range(72):
        offset = 1.45 * np.sin(i / 6)
        frame = cv2.warpAffine(
            ref,
            np.float32([[1, 0, offset], [0, 1, -offset]]),
            paper.shape[::-1],
            flags=cv2.INTER_CUBIC,
        )
        noisy = np.uint8(frame + 0.5 + rng.normal(0, 1.4, paper.shape))
        stack.add(cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR), q)
        if i % 4 == 0:
            avg = stack.float_mean()
    y, x = np.s_[155:177, 100:140]
    ox, oy = stack.origin
    difference = avg[y.start - oy : y.stop - oy, x.start - ox : x.stop - ox, 0] - ref[y, x]
    assert np.mean(np.abs(difference)) < 0.38


def test_similar_brightness_shirt_preserves_ink_while_other_cells_update():
    sb = StableBoard()
    a = np.full((400, 640, 3), 182, np.uint8)
    cv2.putText(a, "Test", (207, 292), 0, 1.8, (32, 32, 32), 4)
    b = a.copy()
    # Blue has almost the same grey value as the board.
    cv2.ellipse(b, (290, 333), (113, 169), 0, 0, 360, (241, 183, 158), -1)
    cv2.circle(b, (290, 135), 54, (77, 85, 132), -1)
    cv2.line(b, (459, 208), (575, 208), (60, 60, 60), 4)
    for i in range(66):
        image = a if i < 10 else b
        kept = sb.update(image, image, i / 8)
    assert np.array_equal(kept[240:310, 212:370], a[240:310, 212:370])
    assert kept[208, 515, 0] == 60
    assert sb.person_mask((640, 400))[300, 320]
    for i in range(66, 80):
        kept = sb.update(a, a, i / 8)
    assert sb.person_mask((640, 400)) is None
    assert np.array_equal(kept, a)


def test_remaining_ink_keeps_pose_through_long_partial_cover(monkeypatch):
    from calypso.detect import Detection
    from calypso.pipeline import Pipeline
    from scenes import load_strong as load

    s = load("no-markers")
    s.output.long_side = 640
    pipe = Pipeline(s)
    pipe.tracker.hold_frames = 5
    q = np.float32([[90, 80], [430, 80], [430, 275], [90, 275]])
    frame = np.full((360, 800, 3), 182, np.uint8)
    cv2.putText(frame, "North", (115, 141), 0, 1.1, (40,) * 3, 3)
    cv2.putText(frame, "South", (120, 236), 0, 1.1, (40,) * 3, 3)
    cv2.putText(frame, "809", (272, 192), 0, 2, (25,) * 3, 5)
    det = Detection(q, "edges", score=0.9)
    monkeypatch.setattr(pipe.finder, "find", lambda f, prior: det)
    for i in range(8):
        result = pipe.process(frame, i / 8)
    kept = pipe.stable.board.copy()
    hidden = frame.copy()
    hidden[:, 240:445] = 55
    for i in range(8, 32):
        det = None if i < 22 else Detection(q + (350, 0), "edges", score=0.94)
        result = pipe.process(hidden, i / 8)
        assert result.corners is not None and np.allclose(result.corners, q)
        assert np.array_equal(kept, pipe.stable.board)
    assert pipe.tracker.locks == 1
    assert pipe.process(frame, 4).status == "tracking"


def test_burst_realigns_after_cover_without_reusing_old_pixels():
    q = np.float32([[20, 20], [329, 20], [329, 229], [20, 229]])
    a = np.full((250, 350, 3), 192, np.uint8)
    cv2.putText(a, "Hello 809", (45, 90), 0, 1.6, (42,) * 3, 3, cv2.LINE_AA)
    stack = SensorStack(8, tol=1, rolling=True)
    stack.add(a, q)
    expected = stack.float_mean().copy()
    stack.pause()
    assert not stack.frames
    b = np.roll(a, (3, -2), axis=(0, 1))
    b[150:170, 170:190] = 99
    stack.add(b, q)
    resumed = stack.float_mean()
    assert np.mean(cv2.absdiff(resumed[:120], expected[:120])) < 0.2
    assert resumed[150, 170, 0] == pytest.approx(99, abs=0.01)
