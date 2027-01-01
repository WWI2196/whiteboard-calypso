"""Cleaning quality, person removal over time and the complete pipeline."""

import csv

import cv2
import numpy as np
import pytest

from calypso.cli import main
from calypso.enhance import Cleaner
from calypso.occlusion import StableBoard
from calypso.pipeline import Pipeline
from calypso.settings import load
from calypso.track import warp_board
from scenes import (
    BOARD_H,
    BOARD_W,
    MARGIN,
    MARKER,
    QUAD_30,
    board_image,
    corner_error,
    ink_mask,
    render,
)


def _metrics(out, dark=False):
    gt = ink_mask(markers=False)
    keep = np.zeros_like(gt)
    keep[12:-12, 12:-12] = True
    s, q = MARKER, MARGIN
    for x, y in [
        (q, q),
        (BOARD_W - q - s, q),
        (BOARD_W - q - s, BOARD_H - q - s),
        (q, BOARD_H - q - s),
    ]:
        keep[y - 10 : y + s + 10, x - 10 : x + s + 10] = False
    near = cv2.dilate(gt.astype(np.uint8), np.ones((9, 9))).astype(bool)
    g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    ink = g > 128 if dark else g < 160
    found = (ink & gt & keep).sum() / (gt & keep).sum()
    false = (ink & ~near & keep).sum() / (~near & keep).sum()
    return found, false, float(g[~near & keep].std())


@pytest.fixture(scope="module")
def board():
    sc = render(QUAD_30)
    return warp_board(sc.frame, sc.corners, (BOARD_W, BOARD_H))


def test_clean_colour_is_complete_and_spotless(board):
    out = Cleaner("colour")(board)
    found, false, bg_std = _metrics(out)
    assert found > 0.98 and false < 0.001 and bg_std < 2.0
    # Check that enhancement preserves the distinct blue and green marker hues.
    b, g, r = out[480, 200:900][(out[480, 200:900].sum(axis=1) < 500)].mean(axis=0)
    assert b > r + 60
    b, g, r = out[680, 200:1000][(out[680, 200:1000].sum(axis=1) < 500)].mean(axis=0)
    assert g > r + 30 and g > b + 30


def test_clean_beats_starter_methods(board):
    c = Cleaner()
    ours = _metrics(c(board, preset="colour"))
    for old in ("divide", "adaptive", "blackhat"):
        theirs = _metrics(c(board, preset=old))
        assert ours[0] >= theirs[0] - 0.005 and ours[2] <= theirs[2] + 0.5, old


def test_dark_mode(board):
    out = Cleaner("dark")(board)
    assert out[50:100, 300:900].mean() < 40  # dark board
    assert out[260:300, 160:600].max() > 200  # light writing


def test_stableboard_keeps_writing_behind_a_person():
    clean_board = Cleaner("colour")(board_image(markers=False))
    sb = StableBoard(still_seconds=0.5, object_seconds=2.0)
    fps, t = 30.0, 0.0
    empty = board_image(markers=False)

    def frame_with_person(x, arm):
        f = empty.copy()
        cv2.ellipse(f, (x, 650), (130, 330), 0, 0, 360, (60, 50, 45), -1)
        cv2.circle(f, (x, 270), 70, (120, 140, 170), -1)
        cv2.line(f, (x + 60, 450), (x + 220, 330 + arm), (60, 50, 45), 40)  # writing arm
        return f

    for _ in range(int(1.0 * fps)):  # Initialise the saved board before occlusion
        sb.update(Cleaner("colour")(empty), empty, now=t)
        t += 1 / fps
    for k in range(int(3.0 * fps)):  # Introduce a person who stops to write
        x = min(300 + 20 * k, 600)
        raw = frame_with_person(x, int(30 * np.sin(k / 2)))
        kept = sb.update(Cleaner("colour")(raw), raw, now=t)
        t += 1 / fps
    region = (slice(300, 900), slice(470, 730))  # Probe the region covered by the person
    diff = cv2.absdiff(kept[region], clean_board[region]).mean()
    assert diff < 3.0, f"person leaked into the kept board (mean diff {diff:.1f})"
    assert (
        sb.person_mask((BOARD_W, BOARD_H)) is not None
    )  # Check that the foreground outline is present


def test_pipeline_end_to_end():
    s = load("classroom")
    s.board.size_cm, s.board.marker_cm, s.board.margin_cm = f"{BOARD_W}x{BOARD_H}", MARKER, MARGIN
    pipe = Pipeline(s.validate())
    statuses = []
    for k in range(8):
        sc = render(QUAD_30, seed=k, people=[(700 + 40 * k, 900, 170, 330)])
        r = pipe.process(sc.frame, now=k / 30)
        statuses.append(r.status)
    assert statuses[0] == "locked" and statuses[-1] == "tracking"
    assert corner_error(r.corners, sc.corners) < 4.0
    assert r.size == (1600, 1200) and r.aspect_source == "board size"
    assert r.board_view.shape == (1200, 1600, 3)
    assert {"detect", "clean", "total"} <= set(r.timings)


def test_pipeline_estimates_shape_without_measurements():
    from scenes import camera_corners

    pipe = Pipeline(load("no-markers"))
    c = camera_corners(40, 8)
    for k in range(20):
        r = pipe.process(render(c, markers=False, seed=k).frame, now=k / 30)
    assert r.aspect_source == "estimated"
    assert r.size[0] / r.size[1] == pytest.approx(4 / 3, rel=0.04)


def test_cli_headless_on_a_clip(tmp_path):
    path = str(tmp_path / "clip.avi")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, (1920, 1080))
    for k in range(12):
        vw.write(render(QUAD_30, seed=k).frame)
    vw.release()
    log = tmp_path / "log.csv"
    assert (
        main(
            [
                "run",
                "--source",
                path,
                "--headless",
                "--log",
                str(log),
                "--board",
                f"{BOARD_W}x{BOARD_H}",
                "--marker",
                str(MARKER),
                "--margin",
                str(MARGIN),
            ]
        )
        == 0
    )
    with open(log) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 12 and rows[-1]["status"] == "tracking" and rows[-1]["method"] == "aruco"
