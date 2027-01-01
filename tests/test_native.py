"""The C++ core and its Python equivalents return the same results."""

import cv2
import numpy as np
import pytest

from calypso import twins
from calypso.native import BACKEND

cpp = pytest.importorskip("calypso_core", reason="C++ core not built")
rng = np.random.default_rng(7)


def test_backend_selected():
    import os

    if os.environ.get("CALYPSO_PURE_PYTHON", "") not in ("", "0"):
        pytest.skip("pure-Python mode requested")
    assert BACKEND == "c++"


def _board_like(h=480, w=640):
    img = np.full((h, w), 60, np.uint8)
    cv2.fillConvexPoly(img, np.int32([[100, 80], [540, 120], [520, 420], [120, 400]]), 220)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


QUAD = np.float32([[100, 80], [540, 120], [520, 420], [120, 400]])


def test_side_support():
    g = _board_like()
    for q in (QUAD, QUAD + 5, QUAD[[0, 1, 2, 3]] * 0.9 + 20):
        a = cpp.side_support(g, np.ascontiguousarray(q, np.float32), 6.4, 12.0, 48)
        b = twins.side_support(g, q, 6.4, 12.0, 48)
        assert np.allclose(a, b, atol=1 / 48 + 1e-6)


def test_fit_line_huber():
    t = np.linspace(0, 100, 60)
    pts = np.stack([t, 0.5 * t + 3 + rng.normal(0, 0.3, t.size)], axis=1)
    pts[::10, 1] += 25  # outliers
    a, b = cpp.fit_line_huber(pts), twins.fit_line_huber(pts)
    assert np.allclose(a, b, atol=1e-9)
    # Verify that outliers do not change the fitted direction.
    assert abs(a[3] / a[2] - 0.5) < 0.02


def test_refine_quad():
    g = cv2.GaussianBlur(_board_like(), (5, 5), 0).astype(np.float32)
    rough = QUAD + np.float32([[3, -2], [-2, 3], [2, 2], [-3, -1]])
    a = cpp.refine_quad(g, np.ascontiguousarray(rough), 8, 60, 8.0)
    b = twins.refine_quad(g, rough, 8, 60, 8.0)
    assert a is not None and b is not None
    assert np.max(np.abs(a - b)) < 1e-3
    assert np.max(np.linalg.norm(a - QUAD, axis=1)) < 1.5


def test_hysteresis():
    v = rng.integers(0, 60, (300, 400)).astype(np.uint8)
    v[100:110, 50:300] = 90
    v[105, 60] = 200
    assert np.array_equal(cpp.hysteresis(v, 40, 120), twins.hysteresis(v, 40, 120))


def test_ink_alpha():
    n = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
    for s in (0.0, 0.5, 0.7, 1.0):
        assert np.array_equal(cpp.ink_alpha(n, s), twins.ink_alpha(n, s))


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_compose(mode):
    h, w = 200, 300
    norm = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    alpha = rng.integers(0, 256, (h, w), dtype=np.uint8)
    gate = (rng.random((h, w)) > 0.5).astype(np.uint8) * rng.integers(
        0, 256, (h, w), dtype=np.uint8
    )
    a = cpp.compose(norm, alpha, gate, 0.03, 0.16, 0.75, mode)
    b = twins.compose(norm, alpha, gate, 0.03, 0.16, 0.75, mode)
    assert np.max(np.abs(a.astype(int) - b.astype(int))) <= 1


def test_range_over_frames():
    s = rng.integers(0, 256, (6, 50, 70), dtype=np.uint8)
    assert np.array_equal(cpp.range_over_frames(s), twins.range_over_frames(s))


def test_stable_update():
    H, W, h, w, gy, gx = 120, 160, 30, 40, 5, 8
    board = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    raw = rng.integers(0, 256, (h, w), dtype=np.uint8)
    cleaned = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    small = rng.integers(0, 256, (h, w), dtype=np.uint8)
    ys, xs = np.linspace(0, H, gy + 1).astype(np.int32), np.linspace(0, W, gx + 1).astype(np.int32)
    ys_s, xs_s = (
        np.linspace(0, h, gy + 1).astype(np.int32),
        np.linspace(0, w, gx + 1).astype(np.int32),
    )
    skip = (rng.random((gy, gx)) > 0.6).astype(np.uint8)
    objects = (rng.random((gy, gx)) > 0.7).astype(np.uint8)
    still = rng.integers(0, 10, (gy, gx)).astype(np.int32)
    b1, r1, b2, r2 = board.copy(), raw.copy(), board.copy(), raw.copy()
    n1 = cpp.stable_update(b1, r1, cleaned, small, ys, xs, ys_s, xs_s, skip, objects, still, 5, 1.5)
    n2 = twins.stable_update(
        b2, r2, cleaned, small, ys, xs, ys_s, xs_s, skip, objects, still, 5, 1.5
    )
    assert n1 == n2 > 0
    assert np.array_equal(b1, b2) and np.array_equal(r1, r2)


def test_bad_shapes_raise():
    with pytest.raises((TypeError, ValueError)):
        cpp.compose(
            np.zeros((10, 10, 3), np.uint8),
            np.zeros((9, 10), np.uint8),
            np.zeros((10, 10), np.uint8),
            0.0,
            0.1,
            1.0,
            0,
        )
