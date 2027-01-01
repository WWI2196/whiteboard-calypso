"""Recovery without markers, protection of the kept board and legibility of faint strokes."""

import cv2
import numpy as np
import pytest

from calypso.enhance import Cleaner
from calypso.geometry import order_corners
from calypso.occlusion import StableBoard
from calypso.pipeline import Pipeline
from calypso.track import CameraMonitor, Tracker
from scenes import QUAD_30, QUAD_55, corner_error, render
from scenes import load_strong as load

Q = np.float32(QUAD_30) / 2


def scene(q):
    return render(q, markers=False, size=(960, 540), glare=False).frame


def locked():
    settings = load("no-markers")
    settings.output.long_side = 640
    pipe = Pipeline(settings)
    frame = scene(Q)
    for i in range(6):
        r = pipe.process(frame, now=i / 30)
    assert corner_error(r.corners, Q) < 2
    return pipe, frame, r.board_view.copy()


def test_covered_edge_cannot_win_by_waiting():
    pipe, frame, clean = locked()
    frame[:, :400] = 40
    for i in range(Tracker.STEADY + 10):
        r = pipe.process(frame, now=1 + i / 15)
        assert corner_error(r.corners, Q) < 2
        kept = pipe.stable.board
        assert np.array_equal(kept[:, :145], clean[:, :145])  # Covered region stays unlearned
        assert cv2.absdiff(kept, clean).mean() < 0.05  # Refresh the uncovered region only
    assert pipe.tracker.locks == 1


def test_steep_angle_change_recovers_without_flashing_bad_warps():
    pipe, _, clean = locked()
    target = np.float32(QUAD_55) / 2 + (85, -10)
    frame = scene(target)
    for i in range(3):
        r = pipe.process(frame, now=1 + i / 15)
        if i < 2:
            assert np.array_equal(r.board_view, clean)
    assert corner_error(r.corners, target) < 2
    assert pipe.tracker.locks == 2


@pytest.mark.parametrize(
    "rotation", [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180]
)
def test_rotating_device_keeps_writing_upright(rotation):
    pipe, frame, clean = locked()
    turned = cv2.rotate(frame, rotation)
    for i in range(10):
        r = pipe.process(turned, now=1 + i / 15)
    assert r.board_view.shape == clean.shape
    assert cv2.absdiff(r.board_view, clean).mean() < 6
    assert pipe.tracker.locks == 2
    assert r.status == "tracking"


def test_no_detections_during_foreground_motion_do_not_clear_lock(monkeypatch):
    pipe, _, clean = locked()
    monkeypatch.setattr(pipe.monitor, "check", lambda frame: "moved")
    pipe.tracker.hold_frames = 4
    for i in range(12):
        r = pipe.process(np.full((540, 960, 3), 70, np.uint8), now=1 + i / 8)
        assert np.array_equal(r.board_view, clean)
    assert pipe.tracker.locks == 1
    assert r.status == "lost" and r.corners is None


def test_monitor_does_not_repeat_a_consumed_bump():
    monitor = CameraMonitor(every=3)
    frame = scene(Q)
    monitor.check(frame)
    monitor.check(frame)
    monitor.check(frame)
    shifted = np.roll(frame, 55, axis=1)
    assert "moved" in [monitor.check(shifted) for _ in range(12)]
    monitor.accept_current(shifted)
    assert monitor.check(shifted) == "ok"


def test_rolled_quad_has_four_different_corners():
    pts = np.float32([[200, 10], [500, 360], [300, 455], [140, 320]])
    assert np.array_equal(order_corners(pts[[1, 0, 3, 2]]), pts)


def test_stationary_presenter_never_becomes_ink_but_new_writing_appears():
    sb = StableBoard()
    a = np.full((400, 640, 3), 222, np.uint8)
    b = a.copy()
    cv2.ellipse(b, (320, 365), (85, 180), 0, 0, 360, (60, 40, 35), -1)
    cv2.line(b, (40, 80), (160, 80), (30, 30, 30), 4)
    for i in range(65):
        x = a if i < 10 else b
        kept = sb.update(x, x, i / 8)
    assert np.array_equal(kept[200:, 240:400], a[200:, 240:400])
    assert kept[80, 80, 0] == 30
    assert sb.person_mask((640, 400))[300, 320]
    sb.update(a, a, 9)
    assert sb.person_mask((640, 400)) is None


def test_default_scan_keeps_faint_strokes_on_a_shaded_noisy_board():
    mask = np.zeros((400, 640), np.uint8)
    cv2.putText(mask, "E = mc2", (40, 200), 0, 2, 255, 2, cv2.LINE_AA)
    level = np.linspace(155, 232, 640) - mask / 255 * 18
    noise = np.random.default_rng(7).normal(0, 2, (*mask.shape, 3))
    board = np.uint8(level[:, :, None] + noise)
    cleaned = Cleaner(load().clean.preset)(board)
    gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    assert (gray[mask > 220] < 140).mean() > 0.90
    assert (gray[mask == 0] < 210).mean() < 0.005


def test_uniform_whiteboard_does_not_lose_all_light_ink():
    board = np.full((400, 640, 3), 222, np.uint8)
    cv2.putText(board, "E = mc2", (40, 200), 0, 2, (199, 199, 199), 2, cv2.LINE_AA)
    out = Cleaner(load().clean.preset)(board)
    assert out[board[:, :, 0] < 202].mean() < 120


def test_half_turn_when_the_border_is_symmetric():
    p = Pipeline(load("no-markers"))
    f = scene([[200, 90], [760, 90], [760, 450], [200, 450]])
    for k in range(6):
        r = p.process(f, k / 30)
    clean = r.board_view.copy()
    for k in range(8):
        r = p.process(cv2.rotate(f, cv2.ROTATE_180), 1 + k / 30)
    assert p.tracker.locks == 2
    assert r.corners[0, 0] > 750 and r.corners[0, 1] > 440
    assert cv2.absdiff(r.board_view, clean).mean() < 5


def test_ghost_has_no_coloured_contour_and_the_frame_is_outside_the_scan():
    from calypso.overlay import frame_board

    p, frame, _ = locked()
    cv2.ellipse(frame, (500, 420), (70, 165), 0, 0, 360, (60, 60, 60), -1)
    for i in range(12):
        r = p.process(frame, now=1 + i / 8)
    assert r.person is not None and r.person.any()
    delta = cv2.absdiff(r.board_view, p.stable.board)
    assert 20 < delta.max() <= 125
    bordered = frame_board(r.board_view)
    rim = (bordered.shape[0] - r.board_view.shape[0]) // 2
    assert rim >= 5 and np.array_equal(bordered[rim:-rim, rim:-rim], r.board_view)
    assert not np.shares_memory(bordered, r.board_view)


def test_high_noise_is_not_ink():
    noise = np.random.default_rng(3).normal(0, 10, (480, 640, 3))
    out = Cleaner("scan")(np.uint8(180 + noise))
    assert (out.min(axis=2) < 190).mean() < 0.001


def test_segmented_person_on_first_frame_is_not_saved():
    sb = StableBoard()
    raw = np.full((400, 640, 3), 235, np.uint8)
    mask = np.zeros(raw.shape[:2], bool)
    mask[180:, 180:400] = True
    raw[mask] = 40
    kept = sb.update(raw, raw, now=0, person_mask=mask)
    assert kept[mask].min() > 220 and raw[mask].max() == 40


def test_distant_board_angle_and_dimensions_do_not_jump_with_corner_noise(monkeypatch):
    from calypso.detect import Detection

    p = Pipeline(load("no-markers"))
    p.shape.long_side = 640
    rng = np.random.default_rng(12)
    f = scene(Q)

    def find(frame, prior):
        noisy = np.float32([[446, 306], [587, 296], [597, 395], [439, 402]]) + rng.normal(
            0, 0.8, Q.shape
        )
        return Detection(noisy.astype(np.float32), "edges", score=1.0)

    monkeypatch.setattr(p.finder, "find", find)
    sizes = set()
    angles = []
    for i in range(40):
        r = p.process(f, now=i / 30)
        if r.corners is not None:
            sizes.add(r.size)
            angles.append(r.pose.angle_deg)
    assert len(sizes) <= 2
    assert np.max(np.abs(np.diff(angles))) < 2


def test_aspect_refinement_does_not_learn_covered_pixels():
    sb = StableBoard()
    clear = np.full((400, 640, 3), 230, np.uint8)
    sb.update(clear, clear, now=0)
    sb.resize((640, 424))
    hidden = np.full((424, 640, 3), 230, np.uint8)
    hidden[100:, 250:390] = 50
    kept = sb.update(hidden, hidden, now=1)
    assert kept.shape == hidden.shape
    assert kept[250, 300, 0] == 230


def test_stationary_ink_keeps_scan_live_when_the_paper_edges_flicker(monkeypatch):
    from calypso.detect import Detection

    p, frame, _ = locked()
    q = p.tracker.corners.copy()
    # Variable corner estimates on a pale wall, while writing stays aligned.
    cv2.line(frame, (355, 184), (380, 184), (30, 30, 30), 2)
    for i in range(10):
        noisy = q + np.float32([[21, 11], [-6, 19], [12, 16], [-20, 9]]) * (1 + i % 2)
        monkeypatch.setattr(
            p.finder, "find", lambda f, prior, q=noisy: Detection(q, "edges", score=0.9)
        )
        r = p.process(frame, now=1 + i / 8)
        assert r.status == "tracking" and r.board_raw is not None
        assert corner_error(r.corners, q) < 1
    assert p.tracker.locks == 1


def test_first_lock_on_faint_paper_with_intermittent_noisy_edges():
    tracker = Tracker()
    q = np.float32([[430, 220], [715, 198], [723, 390], [425, 426]])
    errors = np.float32([[19, -10], [-8, 0], [1, 8], [-22, -3]])
    for scale in [1.0, -1.0, None, 0.8, -1.1, None, 0.0]:
        state = tracker.update(None if scale is None else q + errors * scale, visible_ink=True)
    assert state == "locked"
    assert corner_error(tracker.corners, q) < 2


def test_first_lock_cannot_combine_separate_surfaces_or_a_pan():
    for step in (lambda i: 220 * (i % 2), lambda i: 21 * i):
        tracker = Tracker()
        for i in range(10):
            assert tracker.update(Q + (step(i), 0), visible_ink=True) == "lost"


def test_blank_sheet_waits_for_precise_edges_before_using_its_first_warp(monkeypatch):
    from calypso.detect import Detection

    p = Pipeline(load("no-markers"))
    q = np.float32([[430, 220], [715, 198], [723, 390], [425, 426]])
    errors = np.float32([[19, -10], [-8, 0], [1, 8], [-22, -3]])
    frame = np.full((540, 960, 3), 160, np.uint8)
    det = None
    monkeypatch.setattr(p.finder, "find", lambda f, prior: det)
    for i in range(7):
        det = Detection(q + errors * (-1) ** i, "edges", score=0.9)
        assert p.process(frame, now=i / 30).status == "lost"
    for i in range(3):
        det = Detection(q, "edges", score=0.9)
        r = p.process(frame, now=1 + i / 30)
    assert r.status == "locked"
