"""Python equivalents of the C++ kernels in core/src/kernels.cpp.

Every function returns the same result as its C++ counterpart and uses NumPy and OpenCV. The
functions are the reference for tests/test_native.py and the fallback for installations without a
compiler. A change to one implementation must be made in both.
"""

from __future__ import annotations

import cv2
import numpy as np


def _inward_normal(a, b, centre, unit_first: bool):
    """Return the unit vector that points from side a-b into the board."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if unit_first:
        ln = np.sqrt(dx * dx + dy * dy) + 1e-6
        dx, dy = dx / ln, dy / ln
        nx, ny = -dy, dx
    else:
        nx, ny = -dy, dx
        ln = np.sqrt(nx * nx + ny * ny) + 1e-6
        nx, ny = nx / ln, ny / ln
    m = (a + b) / 2
    if (centre[0] - m[0]) * nx + (centre[1] - m[1]) * ny < 0:
        nx, ny = -nx, -ny
    return np.array([nx, ny])


def side_support(
    gray: np.ndarray, quad: np.ndarray, offset: float, step: float, samples: int = 48
) -> np.ndarray:
    """Return the share of samples on each side where inside minus outside is at least `step`."""
    q = np.asarray(quad, np.float32).astype(np.float64)
    h, w = gray.shape
    centre = q.mean(axis=0)
    t = np.linspace(0.05, 0.95, samples)[:, None]
    out = np.zeros(4, np.float32)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        n = _inward_normal(a, b, centre, unit_first=False)
        pts = a + (b - a) * t
        inner, outer = pts + n * offset, pts - n * offset
        ok = ((inner >= 0) & (inner < [w, h]) & (outer >= 0) & (outer < [w, h])).all(axis=1)
        vi = gray[inner[ok, 1].astype(int), inner[ok, 0].astype(int)].astype(np.float32)
        vo = gray[outer[ok, 1].astype(int), outer[ok, 0].astype(int)].astype(np.float32)
        out[i] = np.float32(np.count_nonzero(vi - vo >= step)) / np.float32(samples)
    return out


def fit_line_huber(pts: np.ndarray, c: float = 1.0, iterations: int = 10) -> np.ndarray:
    """Fit a line by iteratively reweighted total least squares with Huber weights.

    Return (x0, y0, vx, vy).
    """
    p = np.asarray(pts, np.float64)
    wgt = np.ones(len(p))
    for it in range(iterations + 1):
        sw = wgt.sum()
        mx, my = (wgt * p[:, 0]).sum() / sw, (wgt * p[:, 1]).sum() / sw
        dx, dy = p[:, 0] - mx, p[:, 1] - my
        sxx, syy, sxy = (wgt * dx * dx).sum(), (wgt * dy * dy).sum(), (wgt * dx * dy).sum()
        theta = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)
        vx, vy = np.cos(theta), np.sin(theta)
        if it == iterations:
            break
        r = np.abs(-dx * vy + dy * vx)
        wgt = np.where(r <= c, 1.0, c / np.maximum(r, 1e-12))
    return np.array([mx, my, vx, vy])


def refine_quad(
    gray: np.ndarray, quad: np.ndarray, search: int = 8, samples: int = 60, min_step: float = 8.0
) -> np.ndarray | None:
    """Move each side to the strongest brightness step within `search` pixels of its normal.

    A line is fitted to each side and adjacent lines are intersected. Return None when the result is
    unreliable.
    """
    q = np.asarray(quad, np.float32).astype(np.float64)
    h, w = gray.shape
    centre = q.mean(axis=0)
    offs = np.arange(-search, search + 1, dtype=np.float64)
    t = np.linspace(0.1, 0.9, samples)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        n = _inward_normal(a, b, centre, unit_first=True)
        p = a[None, :] + (b - a)[None, :] * t[:, None]  # (S, 2)
        prof_pts = p[:, None, :] + offs[None, :, None] * n[None, None, :]  # (S, L, 2)
        r = np.rint(prof_pts)
        inside = ((r[..., 0] >= 0) & (r[..., 1] >= 0) & (r[..., 0] < w) & (r[..., 1] < h)).all(
            axis=1
        )
        if not inside.any():
            return None
        rr = r[inside].astype(int)
        prof = gray[rr[..., 1], rr[..., 0]].astype(np.float32)  # outside -> inside
        steps = prof[:, 2:] - prof[:, :-2]
        k = steps.argmax(axis=1)
        best = steps[np.arange(len(k)), k]
        keep = best > min_step
        pts = prof_pts[inside][np.arange(len(k)), k + 1][keep]
        if len(pts) < samples // 4:
            return None
        x0, y0, vx, vy = fit_line_huber(pts)
        lines.append(np.array([-vy, vx, x0 * vy - y0 * vx]))
    out = []
    for k in range(4):
        p = np.cross(lines[k - 1], lines[k])
        if abs(p[2]) < 1e-9:
            return None
        out.append(p[:2] / p[2])
    out = np.array(out)
    if np.max(np.sqrt(((out - q) ** 2).sum(axis=1))) > 4.0 * search:
        return None
    return out.astype(np.float32)


def hysteresis(values: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Keep pixels of at least `lo` that are 8-connected to a pixel of at least `hi`.

    Return a mask with the values 0 and 255.
    """
    cand = (values >= lo).astype(np.uint8)
    n, lab = cv2.connectedComponents(cand, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[values >= hi])] = True
    keep[0] = False
    return (keep[lab] * 255).astype(np.uint8)


def ink_alpha(norm: np.ndarray, sat_weight: float = 0.7) -> np.ndarray:
    """Return ink coverage from 0 to 255: max(255 - min(B, G, R), sat_weight * (max - min)).

    The 8.8 fixed-point rounding matches the C++ version.
    """
    b, g, r = cv2.split(norm)
    mn = cv2.min(cv2.min(b, g), r)
    mx = cv2.max(cv2.max(b, g), r)
    k = int(np.floor(np.float32(sat_weight) * np.float32(256) + np.float32(0.5)))
    lut = np.minimum((np.arange(256) * k + 128) >> 8, 255).astype(np.uint8)
    colourful = cv2.LUT(cv2.subtract(mx, mn), lut)
    return cv2.max(cv2.subtract(np.full_like(mn, 255), mn), colourful)


def compose(
    norm: np.ndarray,
    alpha: np.ndarray,
    gate: np.ndarray,
    t_floor: float,
    t_full: float,
    gamma: float,
    mode: int = 0,
) -> np.ndarray:
    """Draw the ink on a uniform board from normalised colour, ink coverage and the ink mask.

    `mode` is 0 for colour, 1 for mono and 2 for dark. The lookup tables match the C++ version.
    """
    f32 = np.float32
    span = max(f32(t_full) - f32(t_floor), f32(1e-4))
    levels = np.arange(256, dtype=f32) / f32(255)
    tone_lut = np.power(np.clip((levels - f32(t_floor)) / span, f32(0), f32(1)), f32(gamma))
    cov_all = tone_lut[alpha] * (gate.astype(f32) / f32(255))
    blank = np.uint8(f32(0.10) * f32(255) + f32(0.5)) if mode == 2 else np.uint8(255)
    out = np.full(norm.shape, blank, np.uint8)
    sel = cov_all != 0
    if not sel.any():
        return out
    cov = cov_all[sel][:, None]
    if mode == 1:
        res = np.repeat(f32(1) - cov, 3, axis=1)
    else:
        am = np.maximum(levels, f32(1e-3))
        ink_lut = np.clip(f32(1) - (f32(1) - levels[None, :]) / am[:, None], f32(0), f32(1))
        ink = ink_lut[alpha[sel][:, None], norm[sel]]
        if mode == 0:
            res = f32(1) - cov * (f32(1) - ink)
        else:
            mx, mn = ink.max(axis=1, keepdims=True), ink.min(axis=1, keepdims=True)
            light = np.where(mx - mn < f32(0.25), f32(0.92), ink / np.maximum(mx, f32(1e-3)))
            res = f32(0.10) * (f32(1) - cov) + light * cov
    out[sel] = (np.clip(res, f32(0), f32(1)) * f32(255) + f32(0.5)).astype(np.uint8)
    return out


def range_over_frames(stack: np.ndarray) -> np.ndarray:
    """Return the maximum minus the minimum of every pixel over a stack of grey frames."""
    return (stack.max(axis=0) - stack.min(axis=0)).astype(np.uint8)


def stable_update(
    board,
    board_raw,
    cleaned,
    small,
    ys,
    xs,
    ys_s,
    xs_s,
    skip,
    objects,
    still,
    n_object: int,
    diff_thresh: float,
) -> int:
    """Copy stationary grid cells of `cleaned` into `board` in place. Return the number copied."""
    gy, gx = skip.shape
    copied = 0
    for j in range(gy):
        for i in range(gx):
            if skip[j, i]:
                continue
            y0, y1, x0, x1 = ys[j], ys[j + 1], xs[i], xs[i + 1]
            if y1 <= y0 or x1 <= x0:
                continue
            new = cleaned[y0:y1, x0:x1]
            if cv2.absdiff(new, board[y0:y1, x0:x1]).mean() <= diff_thresh:
                continue
            if objects[j, i] and still[j, i] < n_object:
                continue
            board[y0:y1, x0:x1] = new
            board_raw[ys_s[j] : ys_s[j + 1], xs_s[i] : xs_s[i + 1]] = small[
                ys_s[j] : ys_s[j + 1], xs_s[i] : xs_s[i + 1]
            ]
            copied += 1
    return copied
