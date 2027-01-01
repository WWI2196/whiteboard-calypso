"""Board detection and tracking on rendered scenes with known corners."""

import cv2
import numpy as np
import pytest

from calypso.detect import BoardFinder, find_board_edges
from calypso.track import CameraMonitor, Tracker
from scenes import (
    MODEL,
    PERSON_CORNER,
    QUAD_30,
    QUAD_55,
    TWO_PEOPLE,
    camera_corners,
    corner_error,
    render,
)

CASES = {
    "30deg": dict(corners=QUAD_30),
    "55deg": dict(corners=QUAD_55),
    "pale_wall": dict(corners=QUAD_30, wall=200),
    "person_corner": dict(corners=QUAD_30, people=PERSON_CORNER),
}


@pytest.mark.parametrize("name", list(CASES))
def test_edges(name):
    sc = render(markers=False, **CASES[name])
    q, score = find_board_edges(sc.frame)
    assert corner_error(q, sc.corners) < 3.0, name


@pytest.mark.parametrize("name", list(CASES) + ["two_people"])
def test_markers_with_board_model(name):
    kw = dict(corners=QUAD_30, people=TWO_PEOPLE) if name == "two_people" else CASES[name]
    sc = render(**kw)
    det = BoardFinder("aruco", MODEL).find(sc.frame)
    assert det is not None and det.method == "aruco"
    assert corner_error(det.corners, sc.corners) < 4.0, name


def test_auto_uses_markers_then_edges():
    with_markers = render(QUAD_30)
    without = render(QUAD_30, markers=False)
    f = BoardFinder("auto", MODEL)
    assert f.find(with_markers.frame).method == "aruco"
    det = f.find(without.frame)
    assert det.method == "edges" and corner_error(det.corners, without.corners) < 3.0


@pytest.mark.parametrize("width_px", [500, 300, 190])
def test_far_mode_small_boards(width_px):
    """Far mode finds boards of 1% to 8% of the frame that normal mode misses."""
    cx, cy = 900, 520
    hw, hh = width_px / 2 * np.cos(np.radians(30)), width_px * 0.75 / 2
    quad = [
        [cx - hw, cy - hh + 10],
        [cx + hw, cy - hh - 10],
        [cx + hw, cy + hh + 10],
        [cx - hw, cy + hh - 10],
    ]
    sc = render(quad, markers=False, blur=0.8, seed=width_px)
    assert BoardFinder("edges").find(sc.frame) is None or width_px >= 300
    det = BoardFinder("edges", far=True).find(sc.frame)
    assert det is not None and corner_error(det.corners, sc.corners) < 0.03 * width_px


def test_far_mode_roi_finds_tiny_markers():
    """Far mode combines a full search with an enlarged search near the last position.

    The markers are about 14 px wide, which corresponds to 6 cm markers at 9 m.
    """
    c = camera_corners(25, 8, distance_cm=900)
    sc = render(c, seed=3, blur=0.8)
    f = BoardFinder("aruco", MODEL, far=True)
    det = f.find(sc.frame, prior=sc.corners + 6)
    assert det is not None and det.markers >= 3
    assert corner_error(det.corners, sc.corners) < 3.0


def test_tracker_smooths_rejects_and_relocks():
    t = Tracker(fixed_camera=False)  # free-moving camera: a consistent move re-locks
    base = np.float32(QUAD_30)
    assert [t.update(base) for _ in range(Tracker.ACQUIRE)] == ["lost", "lost", "locked"]
    rng = np.random.default_rng(0)
    for _ in range(20):
        t.update(base + rng.normal(0, 0.8, base.shape).astype(np.float32))
    assert np.max(np.abs(t.corners - base)) < 1.0  # Small corner jitter is smoothed
    assert t.update(base + 120) == "outlier"  # One outlier leaves the lock in place
    assert np.max(np.abs(t.corners - base)) < 1.0
    states = [t.update(base + 120) for _ in range(5)]  # Consistent motion establishes a new lock
    assert "relocked" in states and np.allclose(t.corners, base + 120, atol=0.5)
    assert t.update(None) == "holding"


def test_camera_monitor_detects_bump():
    sc = render(QUAD_30)
    m = CameraMonitor(every=1)
    assert m.check(sc.frame) == "ok"
    shifted = np.roll(sc.frame, (25, 40), axis=(0, 1))
    states = [m.check(shifted) for _ in range(5)]
    assert states[-1] == "moved"
    assert m.check(np.zeros_like(sc.frame)) == "black"


def test_person_close_to_the_camera_is_not_a_camera_bump():
    """A person near the camera in front of a plain wall must not be reported as a camera movement.

    The stationary board shows that the camera did not move. Regression: 222 false resets in one
    session.
    """
    from calypso.pipeline import Pipeline
    from calypso.settings import load

    sheet = np.float32(
        [[150, 380], [560, 420], [540, 700], [130, 660]]
    )  # little texture to lock on
    pipe = Pipeline(load("no-markers").validate())
    for k in range(60):
        cx = 1700 - min(k, 30) * 20  # walks in, then stands still for 1 s
        r = pipe.process(
            render(
                sheet,
                wall=170,
                markers=False,
                seed=100 + k,
                glare=False,
                people=[(cx, 800, 450, 600)],
            ).frame,
            now=k / 30,
        )
        assert "camera moved: re-locking" not in r.warnings, k
    assert pipe.tracker.locks == 1 and corner_error(r.corners, sheet) < 5


def test_pipeline_relocks_after_a_real_bump():
    from calypso.pipeline import Pipeline
    from calypso.settings import load

    pipe = Pipeline(load("no-markers").validate())
    for k in range(5):
        pipe.process(render(QUAD_30, markers=False, seed=k, glare=False).frame, now=k / 30)
    moved = np.float32(QUAD_30) + (60, 40)
    warned = False
    for k in range(5, 30):
        r = pipe.process(render(moved, markers=False, seed=k, glare=False).frame, now=k / 30)
        warned |= "camera moved: re-locking" in r.warnings
    assert warned and corner_error(r.corners, moved) < 5


def test_camera_monitor_still_sees_a_turned_camera():
    base = render(QUAD_30, markers=False, seed=1, glare=False).frame
    M = cv2.getRotationMatrix2D((960, 540), 1.5, 1.02)
    M[:, 2] += (40, -25)
    bumped = np.clip(
        cv2.warpAffine(
            render(QUAD_30, markers=False, seed=7, glare=False).frame,
            M,
            (1920, 1080),
            borderMode=cv2.BORDER_REFLECT,
        )
        * 0.9,
        0,
        255,
    ).astype(np.uint8)
    m = CameraMonitor(every=1)
    m.check(base)
    assert [m.check(bumped) for _ in range(5)][-1] == "moved"


def test_first_lock_waits_for_agreeing_detections():
    """One wrong detection after the camera opens must not create a lock.

    Regression: the rule for stationary cameras then kept the wrong outline as "occluded".
    """
    t = Tracker()
    bad = np.float32(QUAD_30) + [[0, 0], [60, 0], [90, 40], [0, 0]]
    t.update(bad)
    states = [t.update(np.float32(QUAD_30)) for _ in range(Tracker.ACQUIRE)]
    assert states[-1] == "locked" and corner_error(t.corners, QUAD_30) < 1


def test_wrong_big_lock_gives_way_to_a_still_smaller_board():
    """A smaller board that stays stationary for seconds replaces a lock on the surrounding wall.

    The outline of a person moves, so it does not replace the lock.
    """
    t = Tracker()
    paper = np.float32(QUAD_30)
    c = paper.mean(axis=0)
    wall = c + 1.8 * (paper - c)
    for _ in range(Tracker.ACQUIRE):
        t.update(wall)
    rng = np.random.default_rng(1)
    states = [
        t.update(paper + rng.normal(0, 1.0, (4, 2)).astype(np.float32))
        for _ in range(Tracker.STEADY)
    ]
    assert states[-1] == "relocked" and corner_error(t.corners, paper) < 3


def test_tracker_ignores_a_person_hiding_a_side():
    """An outline that follows a person must not replace the corners with a stationary camera."""
    t = Tracker()
    base = np.float32(QUAD_30)
    for _ in range(Tracker.ACQUIRE):
        t.update(base)
    cut = base.copy()
    cut[[0, 3], 0] += 150  # left side replaced by the person's outline
    states = [t.update(cut) for _ in range(30)]
    assert "relocked" not in states and "occluded" in states
    assert np.allclose(t.corners, base)
    bigger = base.copy()
    bigger[[1, 2], 0] += 60  # Accept a larger outline after more of the board becomes visible
    states = [t.update(bigger) for _ in range(6)]
    assert "relocked" in states


def test_pipeline_keeps_board_when_person_hides_left_edge():
    from calypso.pipeline import Pipeline
    from calypso.settings import load

    pipe = Pipeline(load("no-markers"))
    first = render(QUAD_30, markers=False)
    for k in range(Tracker.ACQUIRE):  # Establish the lock before introducing foreground
        pipe.process(first.frame, now=k / 30)
    for k in range(20):
        sc = render(QUAD_30, markers=False, people=[(560, 700, 190, 420)], seed=k)
        r = pipe.process(sc.frame, now=(k + 1) / 30)
    assert corner_error(r.corners, first.corners) < 3.0
