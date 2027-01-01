"""Small, distant boards with both marker and ballpoint strokes."""

import cv2
import numpy as np
import pytest

from calypso.pipeline import Pipeline
from scenes import load_strong as load


@pytest.mark.parametrize("width,height", [(1280, 720), (1920, 1080), (1552, 1552), (3840, 2160)])
def test_marker_and_fine_pen_on_the_same_sheet(width, height):
    # Capture resolution varies independently of the board output size.
    w = round(width / 6)
    h = round(w * 0.65)
    yy, xx = np.mgrid[:h, :w]
    paper = np.float32([154, 178, 195]) + (xx / w * 22 + yy / h * 9)[:, :, None]
    bold, pen = np.zeros((2, h, w), np.uint8)
    cv2.putText(bold, "Hello", (15, h // 3), 0, w / 440, 255, max(2, w // 90), cv2.LINE_AA)
    cv2.putText(pen, "fine", (w // 3, 4 * h // 5), 0, w / 800, 255, 1, cv2.LINE_AA)
    paper *= 1 - (bold / 255 * 0.8 + pen / 255 * 0.094)[:, :, None]
    blurred = cv2.GaussianBlur(paper, (0, 0), 0.85)
    x, y = width // 3, height // 3
    f = np.full((height, width, 3), 116, np.uint8)
    f[y : y + h, x : x + w] = np.uint8(blurred)
    p = Pipeline(load("no-markers"))
    p.set_corners([[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]])
    r = p.process(f, now=0)
    gray = cv2.cvtColor(r.board_view, cv2.COLOR_BGR2GRAY)

    def resize(a):
        return cv2.resize(a, r.size, interpolation=cv2.INTER_LINEAR)

    assert (gray[resize(bold) > 205] < 120).mean() > 0.95
    assert (gray[resize(pen) > 115] < 170).mean() > 0.70
    outside = cv2.dilate(np.maximum(bold, pen), np.ones((7, 7), np.uint8)) == 0
    assert (gray[resize(outside.astype(np.uint8)) > 0] < 210).mean() < 0.002


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_automatic_lock_on_external_camera_formats(channels):
    f = np.full((720, 1280), 65, np.uint8)
    cv2.rectangle(f, (330, 140), (960, 550), 218, -1)
    cv2.putText(f, "marker", (410, 260), 0, 1.7, 25, 4)
    if channels != 1:
        f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGRA if channels == 4 else cv2.COLOR_GRAY2BGR)
    pipe = Pipeline(load("no-markers"))
    for i in range(4):
        r = pipe.process(f, i / 30)
    assert r.status == "tracking"
    assert np.max(np.abs(r.corners - [[330, 140], [960, 140], [960, 550], [330, 550]])) < 2
    assert r.board_view.shape[2] == 3


def test_camera_size_request_and_negotiated_resolution(monkeypatch, capsys):
    from calypso import capture, cli

    class Camera:
        is_live = True

        def read(self):
            return np.full((480, 640, 3), 90, np.uint8), 1

        def release(self):
            pass

    def open_camera(source, width, height, **kwargs):
        assert (source, width, height) == ("2", 3840, 2160)
        return Camera()

    monkeypatch.setattr(capture, "open_source", open_camera)
    assert (
        cli.main(
            [
                "run",
                "--source",
                "2",
                "--width",
                "3840",
                "--height",
                "2160",
                "--headless",
                "--max-frames",
                "1",
            ]
        )
        == 0
    )
    assert "Camera delivered 640x480" in capsys.readouterr().out
    assert cli.main(["run", "--width", "-1"]) == 2


def test_small_registration_changes_do_not_draw_a_presenter_around_letters():
    from calypso.occlusion import StableBoard

    b = np.full((880, 1200, 3), 210, np.uint8)
    cv2.putText(b, "Hello", (90, 220), 0, 5, (25, 25, 25), 19, cv2.LINE_AA)
    sb = StableBoard()
    sb.update(b, b, now=0)
    for i in range(1, 14):
        shifted = np.roll(b, (i % 7, 8 + i % 6), axis=(0, 1))
        sb.update(shifted, shifted, now=i / 8)
        assert sb.person_mask((1200, 880)) is None


def test_dim_paper_beats_a_bright_gap_in_front_of_the_wall():
    from test_real_paper import SHEET, _beige_wall_with_white_sheet

    from calypso.detect import find_board_edges

    # The sheet and wall have the same luminance. A brighter gap between a person
    # and nearby furniture can dominate the luminance pass.
    f = _beige_wall_with_white_sheet()
    gap = np.int32([[1394, 520], [1564, 644], [1646, 1071], [1356, 1010]])
    cv2.rectangle(f, (1280, 435), (1750, 1079), (45, 43, 41), -1)
    cv2.fillPoly(f, [gap], (92, 134, 171))
    corners, _ = find_board_edges(f)
    assert np.max(np.abs(corners - SHEET)) < 6


def test_another_rectangle_cannot_override_visible_writing(monkeypatch):
    from calypso.detect import Detection
    from scenes import QUAD_30, corner_error, render

    p = Pipeline(load("no-markers"))
    f = render(QUAD_30, markers=False).frame
    for k in range(5):
        p.process(f, k / 30)
    # The sheet boundary blends into the wall while the writing remains aligned.
    blank = np.full_like(f, 190)
    blank[340:800, 610:1380] = f[340:800, 610:1380]
    false = np.float32([[30, 120], [450, 140], [460, 980], [25, 930]])
    monkeypatch.setattr(
        p.finder, "find", lambda frame, prior: Detection(false, "edges", score=0.95)
    )
    for k in range(8):
        r = p.process(blank, (k + 5) / 30)
    assert corner_error(r.corners, QUAD_30) < 3


def test_clipped_wall_opening_cannot_start_a_lock():
    from calypso.detect import find_board_edges

    f = np.full((1080, 1920, 3), 45, np.uint8)
    gap = np.int32([[1334, 455], [1716, 643], [1699, 1080], [1424, 1038]])
    cv2.fillPoly(f, [gap], (110, 160, 183))
    assert find_board_edges(f)[0] is None


def test_colour_fallback_does_not_displace_a_distant_board_with_strong_edges():
    from calypso.detect import BoardFinder
    from scenes import corner_error, render

    # A reflection can lower a distant board's brightness score. The chroma pass
    # may also detect the outline of reflected light on the wall.
    quad = [[592, 515], [696, 504], [696, 605], [592, 594]]
    scene = render(quad, markers=False, blur=0.8, seed=2)
    det = BoardFinder("edges", far=True).find(scene.frame)
    assert det is not None and corner_error(det.corners, scene.corners) < 5


def test_opening_between_people_cannot_project_from_a_rectangular_board():
    from calypso.detect import find_board_edges

    f = np.full((1080, 1920, 3), 45, np.uint8)
    # All four edges are inside the frame, but the two inferred board
    # axes would be nearly parallel even after accounting for perspective.
    gap = np.int32([[1222, 746], [1386, 835], [1488, 1024], [1183, 1031]])
    cv2.fillPoly(f, [gap], (130, 164, 181))
    assert find_board_edges(f)[0] is None
