"""Far mode: ranking of board candidates in furnished rooms and averaging of frames."""

import cv2
import numpy as np
import pytest

from calypso.detect import BoardFinder
from calypso.detect.edges import board_likeness
from calypso.enhance import Cleaner, FrameStack
from calypso.track import warp_board
from scenes import corner_error, ink_mask, render


def quad(cx, cy, bw, ang=30.0, aspect=0.75):
    hw, hh = bw / 2 * np.cos(np.radians(ang)), bw * aspect / 2
    t = 0.12 * hh
    return [
        [cx - hw, cy - hh + t],
        [cx + hw, cy - hh - t],
        [cx + hw, cy + hh + t],
        [cx - hw, cy + hh - t],
    ]


BUSY = [
    ("door", (60, 250, 200, 700)),
    ("poster", (1450, 200, 300, 420)),
    ("window", (1400, 680, 380, 250)),
    ("frame", (300, 80, 180, 140)),
]


@pytest.mark.parametrize("far,bw", [(False, 700), (False, 500), (True, 300), (True, 200)])
@pytest.mark.parametrize("room", ["door", "window", "busy"])
def test_board_wins_over_room_objects(far, bw, room):
    clutter = {
        "door": [("door", (1500, 250, 220, 700))],
        "window": [("window", (1400, 150, 420, 330))],
        "busy": BUSY,
    }[room]
    for k in range(3):
        r = np.random.default_rng(k)
        sc = render(
            quad(r.uniform(750, 1100), r.uniform(450, 600), bw),
            markers=False,
            clutter=clutter,
            seed=k,
            wall=int(r.choice([90, 140])),
        )
        d = BoardFinder("edges", far=far).find(sc.frame)
        assert d is not None and corner_error(d.corners, sc.corners) < max(15, 0.02 * bw + 2), (
            room,
            k,
        )


def test_likeness_orders_board_door_poster_window():
    sc = render(quad(950, 520, 500), markers=False, clutter=BUSY, seed=1)
    g = cv2.cvtColor(sc.frame, cv2.COLOR_BGR2GRAY)
    ref = float(np.percentile(g, 95))
    rect = lambda x, y, w, h: np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])  # noqa: E731
    board = board_likeness(g, sc.corners, ref)
    for name, (x, y, w, h) in [(k, b) for k, b in BUSY]:
        assert board > 2 * board_likeness(g, rect(x, y, w, h), ref), name


def test_known_aspect_prefers_the_right_shape():
    g = np.full((600, 800), 230, np.uint8)
    wide = np.float32([[100, 100], [500, 100], [500, 300], [100, 300]])  # 2:1
    ref = 230.0
    assert board_likeness(g, wide, ref, aspect=2.0) > 3 * board_likeness(g, wide, ref, aspect=0.5)


def test_stack_cuts_noise_and_restarts_when_the_board_moves():
    rng = np.random.default_rng(0)
    clean = np.full((120, 160, 3), 180, np.uint8)
    c = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
    st = FrameStack(4)
    for _ in range(4):
        st.add(np.clip(clean + rng.normal(0, 10, clean.shape), 0, 255).astype(np.uint8), c)
    assert len(st.frames) == 4
    assert np.std(st.mean().astype(float) - clean) < 6.5  # ~10 / sqrt(4) = 5
    st.add(clean, c)  # oldest frame drops out
    assert len(st.frames) == 4
    st.add(clean, c + 2)  # board moved: start over
    assert len(st.frames) == 1 and np.array_equal(st.mean(), clean)


def _scores(clean_board, truth):
    """Return recall, precision and F1 of the cleaned ink with a tolerance of 2 px.

    The cleaner widens distant strokes slightly. The tolerance makes the test sensitive to specks
    and broken strokes, which reduce legibility, and not to a small change in width.
    """
    ink = cv2.cvtColor(clean_board, cv2.COLOR_BGR2GRAY) < 160
    near = cv2.dilate(truth.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    p = (ink & near).sum() / max(1, ink.sum())
    r = (ink & truth).sum() / truth.sum()
    return r, p, 2 * p * r / max(1e-9, p + r)


@pytest.mark.parametrize("noise", [25, 35])
def test_stacking_keeps_strokes_on_a_far_dim_board(noise):
    """The mean of eight frames preserves strokes that a single noisy frame loses.

    The board is 320 px wide in a dim 1080p frame.
    """
    q = quad(900, 520, 320)
    size = (800, 600)
    truth = cv2.resize(ink_mask().astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    frames = [
        render(q, markers=False, seed=s, noise=noise, exposure=0.6, glare=False) for s in range(8)
    ]
    st = FrameStack(8)
    for sc in frames:
        st.add(warp_board(sc.frame, sc.corners, size), frames[0].corners)
    cleaner = Cleaner("colour")
    r1, _, f1 = _scores(cleaner(warp_board(frames[0].frame, frames[0].corners, size)), truth)
    r8, p8, f8 = _scores(cleaner(st.mean()), truth)
    assert r8 > 0.9 and r8 > r1 + 0.2, (r1, r8)
    assert p8 > 0.8 and f8 > f1 + 0.05, (f1, f8)


def test_far_preset_turns_stacking_on():
    from calypso.pipeline import Pipeline
    from calypso.settings import load

    assert Pipeline(load("far")).stack.n == 4
    p = Pipeline(load("classroom"))
    assert p.stack.n == 1
    p.set_far(True)
    assert p.stack.n == 4
