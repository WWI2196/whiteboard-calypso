"""Rooms with similar objects, based on observations with a real camera.

The scenes include a cupboard, a curtain, a board darker than the ceiling, a board that extends
beyond the frame and the reflection of a lamp.
"""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from calypso.detect import BoardFinder, cut_side, edges, find_board_edges
from calypso.enhance import Cleaner, natural, pen_look, room_light
from calypso.person import board_in_shadow
from calypso.pipeline import Pipeline, StillPicture
from calypso.settings import load


def _room(shift=0, board=True, noise=0):
    """Render a bright ceiling, a dim wall, a brown cupboard and a grey board with blue writing."""
    img = np.full((1080, 1920, 3), (80, 95, 100), np.uint8)
    cv2.fillPoly(img, [np.int32([[0, 0], [1920, 0], [1920, 330], [0, 560]])], (205, 210, 212))
    cv2.fillPoly(img, [np.int32([[120, 110], [420, 200], [410, 760], [90, 700]])], (25, 38, 95))
    corners = np.float32([[900, 420], [1700, 300], [1690, 960], [915, 900]]) + np.float32(
        [shift, 0]
    )
    if board:
        flat = np.full((600, 800, 3), (150, 138, 132), np.uint8)
        for i in range(4):
            cv2.putText(
                flat, "Stereo vision", (90, 150 + 110 * i), 0, 2.2, (95, 60, 45), 5, cv2.LINE_AA
            )
        cv2.rectangle(flat, (0, 0), (799, 599), (70, 70, 70), 10)
        m = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [800, 0], [800, 600], [0, 600]]), corners
        )
        mask = cv2.warpPerspective(np.full((600, 800), 255, np.uint8), m, (1920, 1080))
        img[mask > 127] = cv2.warpPerspective(flat, m, (1920, 1080))[mask > 127]
    img = cv2.GaussianBlur(img, (0, 0), 1)
    if noise:
        img = np.uint8(np.clip(img + np.random.default_rng(noise).normal(0, 2, img.shape), 0, 255))
    return img, corners


def _pipeline():
    s = load("classroom")
    s.occlusion.segmenter = False
    return Pipeline(s)


def test_brown_cupboard_is_not_a_board():
    img, _ = _room(board=False)
    assert find_board_edges(img)[0] is None
    p = _pipeline()
    assert all(p.process(img, now=i / 30).corners is None for i in range(12))


def test_board_darker_than_the_ceiling():
    img, corners = _room()
    det = BoardFinder().find(img)
    assert det is not None and np.linalg.norm(det.corners - corners, axis=1).max() < 20


def test_cut_off_board_locks_and_asks_for_a_turn():
    img, _ = _room(shift=260)  # Right edge extends 30 px outside the frame
    p = _pipeline()
    for i in range(40):
        r = p.process(_room(shift=260, noise=i + 1)[0], now=i / 30)
    assert r.status == "tracking" and cut_side(r.corners, 1920, 1080) == "right"
    assert "Board runs out of view: turn the camera right" in r.warnings
    # Turning the camera brings the whole board into view.
    for i in range(40, 220):
        img, corners = _room(noise=i + 1)
        r = p.process(img, now=i / 30)
    assert np.linalg.norm(r.corners - corners, axis=1).max() < 20
    assert not any("runs out" in w for w in r.warnings)


@pytest.mark.parametrize(
    "quad, side",
    [
        ([[500, 200], [1919, 200], [1919, 800], [500, 800]], "right"),
        ([[500, 0], [1500, 0], [1500, 800], [500, 800]], "top"),
        ([[500, 200], [1500, 200], [1500, 800], [500, 800]], None),
        ([[200, 200], [900, 200], [900, 900], [3, 900]], "left"),  # one corner
    ],
)
def test_cut_side(quad, side):
    assert cut_side(np.float32(quad), 1920, 1080) == side


def test_board_with_one_corner_at_the_edge_of_the_picture():
    img, corners = _room(shift=205)
    det = BoardFinder().find(img)
    assert (
        det is not None
        and np.linalg.norm(np.clip(det.corners - corners, -999, 999), axis=1).max() < 25
    )


def test_lamp_reflection_and_frame_leave_no_ink():
    b = np.full((1200, 1600, 3), (150, 138, 132), np.uint8)
    b[:, :22] = 215  # metal frame
    y, x = np.mgrid[:1200, :1600]
    lamp = np.exp(-((x - 1000) ** 2 + (y - 140) ** 2) / (2 * 45**2))[:, :, None]
    b = np.uint8(np.clip(b + 260 * lamp, 0, 255))
    cv2.putText(b, "Stereo vision", (300, 700), 0, 3, (95, 60, 45), 6, cv2.LINE_AA)
    out = Cleaner("scan")(cv2.GaussianBlur(b, (0, 0), 1.5)).min(axis=2) < 200
    assert out[600:740, 280:1050].mean() > 0.03
    out[600:740, 280:1050] = False
    assert out[20:-20, 20:-20].mean() < 0.0005


def test_still_picture_skips_the_search_and_movement_does_not():
    p = _pipeline()
    calls = []
    find = p.finder.find
    p.finder.find = lambda *a, **k: calls.append(1) or find(*a, **k)
    for i in range(20):
        p.process(_room(noise=i + 1)[0], now=i / 30)
    calls.clear()
    for i in range(20, 50):
        p.process(_room(noise=i + 1)[0], now=i / 30)
    assert len(calls) <= 8  # every 6th frame
    s = StillPicture()
    img, _ = _room()
    s.check(img)
    s.searched()
    assert s.check(img)
    assert not s.check(np.roll(img, 2, axis=1))


def test_an_outline_along_the_rail_of_a_stand_is_moved_to_the_board():
    """The lower edge of the outline must follow the board and not the bright rail below it."""
    img = np.full((483, 640), 40, np.uint8)
    board = np.float32([[43, 111], [326, 76], [325, 342], [20, 330]])
    cv2.fillPoly(img, [np.int32([[329, 120], [340, 120], [343, 483], [332, 483]])], 200)  # post
    cv2.fillPoly(img, [np.int32([[14, 358], [332, 367], [332, 379], [14, 370]])], 200)  # rail
    cv2.fillPoly(img, [np.int32(board)], 215)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    along_the_rail = np.float32([[43, 111], [321, 76], [342, 380], [21, 316]])
    found, _ = edges._trim(img, along_the_rail)
    assert (
        np.abs(found - board).max() < 10
    )  # Full-resolution edge refinement reduces the previous 38 px error
    assert edges._trim(img, board) is None
    cv2.ellipse(
        img, (200, 340), (70, 110), 0, 0, 360, 50, -1
    )  # somebody in front of the bottom edge
    assert edges._trim(img, board) is None


def test_board_is_shown_in_the_light_of_the_room():
    board = np.full((40, 60, 3), 250, np.uint8)
    white, dim, warm = (
        room_light(board, np.float32(c))[0, 0]
        for c in ((250, 250, 250), (90, 90, 90), (150, 190, 220))
    )
    assert (white == 250).all() and 170 < dim[0] < 200
    assert warm[2] > warm[1] > warm[0] > 170  # Preserve a small amount of the reflection


def _written(blur=0.0, contrast=1.0, width=3):
    """Render a board with thin or wide strokes, seen through blur or haze."""
    ink = np.zeros((574, 820), np.float32)
    for i in range(24):
        cv2.ellipse(
            ink,
            (70 + 130 * (i % 6), 90 + 130 * (i // 6)),
            (45, 35),
            0,
            0,
            300,
            0.22,
            width,
            cv2.LINE_AA,
        )
    ink = cv2.GaussianBlur(ink, (0, 0), 0.8 + blur) * contrast
    return np.uint8(225 * (1 - ink) + 0.5)[:, :, None].repeat(3, axis=2)


def _drawn(board):
    out = Cleaner("natural").natural(board)
    return 1 - np.percentile(out, 3) / 250


def test_look_adapts_to_haze_but_leaves_a_good_picture_alone():
    good, hazy = _written(), _written(contrast=0.3)
    light = np.full_like(good, 225)
    assert pen_look(good, light)[1] > pen_look(_written(blur=1.8), light)[1] + 0.1
    assert pen_look(_written(width=12), light)[1] > 0.34  # Do not classify a wide stroke as defocus
    assert pen_look(light, light) is None
    plain = 1 - np.percentile(natural(good, light), 3) / 250
    assert abs(_drawn(good) - plain) < 0.02
    assert _drawn(hazy) > 1.2 * (1 - np.percentile(natural(hazy, light), 3) / 250)
    assert _drawn(hazy) < _drawn(good)


def test_outline_does_not_jump_to_the_post_beside_the_board():
    """A person who touches the post of the stand must not extend the outline to the post."""
    p = Pipeline(load("vr"))
    img = np.full((960, 1280, 3), 45, np.uint8)
    board = np.float32([[90, 200], [640, 150], [650, 700], [60, 680]])
    post = board + np.float32([[0, 0], [24, -2], [24, 1], [0, 0]])
    cv2.fillPoly(img, [np.int32([[652, 150], [664, 149], [674, 900], [662, 900]])], (200,) * 3)
    cv2.fillPoly(img, [np.int32(board)], (215,) * 3)
    img = cv2.GaussianBlur(img, (5, 5), 0)

    def outline(prior, seen, frames=20):
        det = SimpleNamespace(corners=seen, score=0.99, weak=False)
        for _ in range(frames):
            q = p._keep_outline(img, det, prior, seen, False, False, False)[0]
        return q

    assert outline(board, post) is board
    inside = board + np.float32([[0, 0], [-24, 2], [-24, 0], [0, 0]])  # its right side is no edge
    assert np.abs(outline(inside, board, 10) - board).max() < 1


def test_corner_left_on_the_stand_is_pulled_in(monkeypatch):
    p = Pipeline(load("vr"))
    frame, corners = _room()
    wrong = corners.copy()
    wrong[3] += (-28, 6)
    monkeypatch.setattr(
        p._view, "same", lambda *a: True
    )  # Stub the image comparison to agree with the reference
    p._view.changed = 1
    det = SimpleNamespace(
        corners=corners, score=0.9, weak=False
    )  # A stable pose with residual alignment error

    def outline(frames=20):
        p._finds.clear()
        for _ in range(frames):
            q = p._keep_outline(frame, det, wrong, False, False, False, False)[0]
            if q is not wrong:
                return q
        return wrong

    assert np.abs(outline() - corners).max() < 1
    monkeypatch.setattr(p, "_covered", lambda q: True)  # Retain the corner while it may be occluded
    assert outline() is wrong
    monkeypatch.undo()


@pytest.mark.parametrize("light", [(225, 225, 225), (60, 60, 60), (120, 180, 225), (225, 195, 160)])
def test_shadow_beside_an_arm_is_board_but_a_grey_shirt_is_not(light):
    kept = np.full((840, 1200, 3), 250, np.uint8)
    for i in range(7):
        cv2.putText(
            kept,
            "Stereo vision and depth",
            (40, 110 + 110 * i),
            2,
            1.8,
            (150, 90, 50),
            4,
            cv2.LINE_AA,
        )
    front = (
        cv2.ellipse(np.zeros((840, 1200), np.uint8), (600, 420), (250, 210), 0, 0, 360, 1, -1) > 0
    )
    edge = cv2.GaussianBlur(np.float32(front), (0, 0), 5)[:, :, None]
    board = (np.float32(kept) / 250) ** 0.6 * np.float32(light)
    noise = np.random.default_rng(0).normal(0, 2, board.shape)
    shadow, shirt = (
        np.uint8(np.clip(b + noise, 0, 255))
        for b in (board * (1 - 0.45 * edge), board * (1 - edge) + 0.55 * np.float32(light) * edge)
    )
    assert board_in_shadow(front, shadow, kept)[front].mean() > 0.9
    assert board_in_shadow(front, shirt, kept) is None


def test_hard_shadow_of_an_arm_is_not_a_drawing_but_a_drawing_stays():
    """A shadow darker than half of the board must not appear as grey streaks."""
    kept = np.full((542, 687, 3), 250, np.uint8)
    cv2.rectangle(
        kept, (450, 60), (560, 170), (40, 40, 40), -1
    )  # Filled drawing present in the reference sample
    board = np.uint8(kept * 0.82)
    board[250:, 200:265] = np.uint8(board[250:, 200:265] * 0.35)
    board = cv2.GaussianBlur(board, (0, 0), 1)
    person = np.zeros(board.shape[:2], bool)
    person[300:, :60] = True
    inside = np.s_[350:500, 206:259]
    before, now = (Cleaner("natural").natural(board, None, person, k) for k in (None, kept))
    assert before[inside].mean() < 100 and now[inside].mean() > 235
    assert now[90:140, 480:530].mean() < 90
