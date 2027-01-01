"""Scanner-style box on the camera window and corners moved by hand."""
import numpy as np
import pytest
from scenes import QUAD_30, corner_error, render

from calypso.overlay import draw_camera, magnifier
from calypso.pipeline import FrameResult, Pipeline
from calypso.scanbox import CornerEditor, ScanBox, guide_box
from calypso.settings import load

SIZE = (1920, 1080)


def test_guide_box_is_centred_with_the_board_shape():
    g = guide_box(SIZE, aspect=1.5)
    w, h = g[1, 0] - g[0, 0], g[3, 1] - g[0, 1]
    assert w / h == pytest.approx(1.5)
    assert g[:, 0].mean() == pytest.approx(960) and g[:, 1].mean() == pytest.approx(540)
    assert (g >= 0).all() and (g[:, 0] <= 1920).all() and (g[:, 1] <= 1080).all()


def test_box_glides_from_the_guide_onto_the_board():
    box, target = ScanBox(glide_s=0.12), np.float32(QUAD_30)
    start = box.update(None, SIZE, 1 / 30)
    assert np.allclose(start, guide_box(SIZE))
    first = box.update(target, SIZE, 1 / 30)
    assert 5 < corner_error(first, target) < corner_error(start, target)      # Animate toward the new corner positions
    for _ in range(20):                                                         # 0.7 s at 30 fps
        shown = box.update(target, SIZE, 1 / 30)
    assert corner_error(shown, target) < 1.0
    assert np.allclose(box.update(target + 50, SIZE, 1 / 30, snap=True), target + 50)


def test_editor_grabs_only_a_nearby_corner_and_moves_it():
    ed, q = CornerEditor(), np.float32(QUAD_30)
    assert not ed.press((1000, 600), q, radius=25)          # Clicking inside the board selects no handle
    assert ed.press((1495, 310), q, radius=25) and ed.active == 1
    moved = ed.drag((1520, 280))
    assert np.allclose(moved[1], (1520, 280)) and np.allclose(np.delete(moved, 1, 0), np.delete(q, 1, 0))
    ed.release()
    assert ed.active is None and ed.drag((0, 0)) is None


def test_manual_corners_drive_the_pipeline_until_back_to_auto():
    sc = render(QUAD_30, markers=False, seed=1)   # Use the edge detector's board corners
    pipe = Pipeline(load("classroom").validate())
    for k in range(3):
        auto = pipe.process(sc.frame, now=k / 30)
    assert auto.status != "manual" and corner_error(auto.corners, sc.corners) < 3

    nudged = np.float32(sc.corners) + [[-30, -20], [25, -20], [25, 20], [-30, 20]]
    pipe.set_corners(nudged[[2, 0, 3, 1]])                   # Normalise corner order to TL, TR, BR, BL
    r = pipe.process(sc.frame, now=0.2)
    assert r.status == r.method == "manual" and r.detection is None
    assert np.allclose(r.corners, nudged) and r.board_raw is not None and r.board_view is not None

    wide = np.float32([[300, 200], [1700, 200], [1700, 600], [300, 600]])   # The updated outline is wider
    pipe.set_corners(wide)
    r2 = pipe.process(sc.frame, now=0.3)
    assert r2.size[0] / r2.size[1] > 2 * r.size[0] / r.size[1]               # A manual edit changes the board shape

    pipe.clear_corners()
    for k in range(3):
        back = pipe.process(sc.frame, now=0.4 + k / 30)
    assert back.status != "manual"
    assert corner_error(back.corners, sc.corners) < 3


def test_guide_box_corner_can_be_dragged_when_nothing_is_found():
    pipe = Pipeline(load("classroom").validate())
    blank = np.full((1080, 1920, 3), 90, np.uint8)
    assert pipe.process(blank, now=0.0).corners is None
    g, ed = guide_box(SIZE), CornerEditor()
    assert ed.press(g[2] + 5, g, radius=25)                  # bottom-right bracket of the guide box
    pipe.set_corners(ed.drag((1700, 1000)))
    r = pipe.process(blank, now=0.1)
    assert r.status == "manual"
    assert np.allclose(r.corners[2], (1700, 1000))
    assert r.board_view is not None


def test_reset_drops_manual_corners():
    pipe = Pipeline(load("classroom").validate())
    pipe.set_corners(QUAD_30)
    pipe.reset()
    assert pipe.manual is None


def test_camera_view_tints_the_board_and_shows_the_guide_when_searching():
    frame = np.full((1080, 1920, 3), 120, np.uint8)
    found = FrameResult(status="tracking", corners=np.float32(QUAD_30))
    vis = draw_camera(frame, found, {})
    assert not np.array_equal(vis[600, 1000], frame[600, 1000])             # Tint pixels inside the board
    assert np.array_equal(vis[1000, 100], frame[1000, 100])                 # Preserve pixels outside the board
    lost = draw_camera(frame, FrameResult(), {})
    g = guide_box((1920, 1080)).astype(int)
    assert not np.array_equal(lost[g[0, 1], g[0, 0]], frame[g[0, 1], g[0, 0]])   # guide bracket drawn


def test_magnifier_centres_on_the_point():
    frame = np.zeros((200, 200, 3), np.uint8)
    frame[100, 100] = 255
    big = magnifier(frame, 100, 100, r=10, zoom=4)
    assert big.shape[:2] == (80, 80) and big[42, 42].max() == 255
