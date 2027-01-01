"""Cleaning of the rectified board.

The default look, `natural`, divides the camera picture by its estimated lighting and applies a
contrast curve. The colours and shapes of the strokes remain those of the camera.

The `scan`, `colour`, `mono` and `dark` looks redraw the ink in these stages:

  1. Board lighting per colour channel: reduce, dilate the bright board over the dark strokes,
     blur and enlarge. Division by the result removes uneven light and the colour cast of the room
     (clemuuuu/Whiteboard_scanner, Ryker32/Olympus_Whiteboard). Regions covered by a person can be
     excluded (Olympus_Whiteboard).
  2. Ink coverage from darkness and from chroma, which preserves pale markers such as yellow and
     orange (Olympus_Whiteboard).
  3. Glare mask: faint marks in areas much brighter than the smooth lighting are reflections
     (diegosg-dev/tabula).
  4. Hysteresis: faint pixels are kept only when they connect to strong ones. The thresholds follow
     the noise of every frame, measured as its median absolute deviation (tabula). [C++ core]
  5. Composition: the background becomes uniformly white (clemuuuu). The marker colour is recovered
     by unmixing translucent ink, ink = 1 - (1 - observed) / coverage (Olympus_Whiteboard). Dark
     mode draws light ink on a dark board. [C++ core]

The sharpening of the scan look follows andrewdcampbell/OpenCV-Document-Scanner. The optional fine
grid uses accelerated shrinkage based on the FISTA method described in PyLops. Its forward model and
ink constraints were developed for this project.

The `divide`, `blackhat` and `adaptive` methods are included for comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import shrink
from .native import kernels

MODES = {"colour": 0, "mono": 1, "dark": 2}


@dataclass
class CleanParams:
    """Parameters of the `scan` and `colour` looks. The `natural` look does not use them."""

    sat_weight: float = 0.7  # Weight for chromatic ink coverage, including pale markers
    glare_ratio: float = 1.12  # Glare threshold relative to the local lighting estimate
    lo_min: int = 12  # Minimum weak-ink coverage (0–255)
    hi_min: int = 34  # Minimum peak coverage required within a stroke (0–255)
    noise_k: float = 4.0  # Noise multiplier in the weak threshold
    gamma: float = 0.75  # Ink tone curve exponent. Values below 1 darken strokes.
    gate_dilate: int = 3  # Expand the mask to preserve antialiased stroke edges


def _without_reflections(small: np.ndarray) -> np.ndarray:
    """Replace reflections of lamps and windows, and strips of metal frame, with the surrounding
    board.

    A reflection is not part of the board lighting. It would increase the estimate in its
    surroundings and turn the bare board there black.
    """
    sh, sw = small.shape[:2]
    # Use a wide median to suppress marks and writing. Reflect the image at the boundary
    # to keep the estimate from favouring a strip along the edge.
    wide = max(9, round(max(sw, sh) / 3) | 1)
    m = min(wide // 2, sw - 1, sh - 1)
    without = cv2.medianBlur(cv2.copyMakeBorder(small, m, m, m, m, cv2.BORDER_REFLECT_101), wide)[
        m:-m, m:-m
    ]
    spot = (
        cv2.subtract(
            cv2.cvtColor(small, cv2.COLOR_BGR2GRAY),
            cv2.convertScaleAbs(cv2.cvtColor(without, cv2.COLOR_BGR2GRAY), alpha=1.12),
        )
        > 0
    )
    if not spot.any():
        return small
    # Widen the margin for larger reflections because their boundaries fade more gradually.
    grow = 2 * max(1, round(max(sw, sh) / 60)) + 1
    spot = cv2.dilate(np.uint8(spot), np.ones((grow, grow), np.uint8)) > 0
    small = small.copy()
    small[spot] = without[spot]
    return small


def board_lighting(board: np.ndarray, exclude: np.ndarray | None = None) -> np.ndarray:
    """Estimate the lighting of the bare board in every colour channel at the size of `board`."""
    h, w = board.shape[:2]
    # Estimate slowly varying illumination at one-eighth resolution.
    sw, sh = max(8, w // 8), max(8, h // 8)
    small = shrink(board, (sw, sh))
    if exclude is not None and exclude.any():
        ex = cv2.resize(exclude.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
        if not ex.all():
            small = cv2.inpaint(small, ex, 3, cv2.INPAINT_TELEA)
    k = max(3, (w // 320) | 1)  # Use a window wider than a marker stroke at this scale
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    small = cv2.dilate(small, disk)
    # Measure local brightness inside the reflection. Inset the sample by one pixel
    # to exclude the surrounding board, preserving contrast on strokes inside the glare.
    closed = cv2.erode(small, disk)
    inside = cv2.erode(closed, np.ones((3, 3), np.uint8))
    small = cv2.GaussianBlur(_without_reflections(small), (0, 0), k)
    bright = cv2.subtract(
        cv2.cvtColor(inside, cv2.COLOR_BGR2GRAY),
        cv2.convertScaleAbs(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), alpha=1.05),
    )
    cv2.copyTo(inside, bright, small)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _scan_colour(norm: np.ndarray) -> np.ndarray:
    """Measure the pigment of a stroke independently of its brightness.

    The channel range, as in Olympus_Whiteboard, is measured on a lightly smoothed image after the
    lighting correction. It treats all hues equally, unlike the difference between grey and the
    darkest channel. The original pixels are used for rendering, so adjacent marker colours do not
    mix.
    """
    b, g, r = cv2.split(cv2.GaussianBlur(norm, (3, 3), 0.72))
    spread = cv2.subtract(cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r))
    sample = spread[::4, ::4]
    median = int(np.median(sample))
    mad = int(np.median(cv2.absdiff(sample, median)))
    floor = min(40, max(7, median + 6 * mad))
    # Require stronger chroma near dark edges to keep camera fringing out of neutral strokes.
    dark = cv2.bitwise_not(cv2.min(cv2.min(b, g), r))
    nearby = cv2.dilate(dark, np.ones((5, 5), np.uint8))
    threshold = cv2.convertScaleAbs(nearby, alpha=0.12, beta=floor)
    colour = cv2.subtract(spread, threshold)
    # Extend colour to antialiased edges only where adjacent pixels support it.
    # A one-pixel stroke has supporting pixels along its length.
    support = cv2.boxFilter(cv2.compare(colour, 0, cv2.CMP_GT), -1, (3, 3))
    return cv2.bitwise_and(colour, cv2.compare(support, 80, cv2.CMP_GT))


def _scan_density(alpha, lo, hi, gamma):
    """Stretch the local ink range while keeping separate strokes distinct.

    A single global curve saturates a blurred edge long before its centre. This function preserves
    the measured ramp around each strong peak and removes only a shallow background level, which
    keeps solid fills intact.
    """
    base = cv2.erode(alpha, np.ones((5, 5), np.uint8))
    # An adaptive limit preserves the centres of wide, faint strokes.
    limit = cv2.convertScaleAbs(cv2.dilate(alpha, np.ones((7, 7), np.uint8)), alpha=0.2)
    base = cv2.GaussianBlur(cv2.min(base, cv2.min(limit, 18)), (5, 5), 1.0)
    depth = cv2.subtract(alpha, base)
    peak = cv2.dilate(depth, np.ones((7, 7), np.uint8))
    # Allow for JPEG ringing near bold strokes while retaining sensitivity elsewhere.
    window = min(23, max(9, round(max(alpha.shape) / 90) | 1))
    near = cv2.dilate(peak, np.ones((window, window), np.uint8))
    floor = cv2.max(
        cv2.convertScaleAbs(peak, alpha=0.25), cv2.min(cv2.convertScaleAbs(near, alpha=0.105), 16)
    )
    floor = cv2.max(cv2.min(floor, 31), round(lo * 0.5))
    full = cv2.max(cv2.min(cv2.convertScaleAbs(peak, alpha=0.99), 168), max(16, hi))
    ramp = cv2.divide(cv2.subtract(depth, floor), cv2.subtract(full, floor), scale=255)
    # Use the camera noise floor where faint strokes lack a strong edge response.
    weak = cv2.compare(near, max(42, 2 * hi), cv2.CMP_LT)
    faint = cv2.convertScaleAbs(
        cv2.subtract(depth, round(0.5 * lo)), alpha=255 / (max(15, hi * 1.05) - 0.5 * lo)
    )
    cv2.copyTo(faint, weak, ramp)
    curve = np.uint8(np.rint(255 * (np.arange(256) / 255) ** gamma))
    return cv2.LUT(ramp, curve)


def _separate_strokes(smooth: np.ndarray, ink: np.ndarray, sigma: float) -> np.ndarray:
    """Preserve thin ridges and open bright gaps between adjacent strokes.

    The method follows the Hessian ridge filters in scikit-image and uses both curvatures, so the
    result does not depend on the direction of the pen. Only ink that passed the noise check is
    changed.
    """
    xx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, scale=0.25)
    yy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, scale=0.25)
    xy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, scale=0.25)
    span = cv2.magnitude(xx - yy, 2 * xy)
    ridge = cv2.max((span + xx + yy) * 0.5, 0)
    gap = cv2.max((span - xx - yy) * 0.5, 0)
    # Cap the gain to suppress texture amplification. Retain a minimum gain at
    # junctions so a local contrast minimum cannot split a continuous stroke.
    weight = np.clip((ridge - 2 * gap) / sigma, -1.0, 0.24)
    return cv2.multiply(ink, 1 + 0.7 * weight, dtype=cv2.CV_8U)


def scan_grid(native, size):
    """Return the size of the fine grid, limited to small boards with enough output pixels."""
    w, h = native
    if max(native) <= 480 and size[0] >= 2 * w and size[1] >= 2 * h:
        return 2 * w, 2 * h
    return native


def _fine_coverage(observed: np.ndarray, sigma: float, blur: float) -> np.ndarray:
    """Estimate ink coverage on a grid with twice the resolution of the camera.

    Each camera pixel integrates a blurred 2x2 block. The reverse operation distributes its residual
    evenly over the block and applies the same blur. A step of four compensates for the averaging.
    The estimate is non-negative, and the fixed number of iterations limits the fitting of noise.
    """
    target = observed - 1.25 * sigma
    size = target.shape[1::-1]
    grid = (2 * size[0], 2 * size[1])
    current = estimate = cv2.resize(cv2.max(target, 0), grid)
    # The area average already contributes some of the measured blur.
    radius = 1.85 * blur
    for i in range(28):
        projected = cv2.GaussianBlur(estimate, (0, 0), radius)
        error = target - cv2.resize(projected, size, interpolation=cv2.INTER_AREA)
        correction = cv2.resize(error, grid, interpolation=cv2.INTER_NEAREST)
        updated = cv2.max(estimate + cv2.GaussianBlur(correction, (0, 0), radius), 0)
        momentum = i / (i + 3)
        estimate = cv2.addWeighted(updated, 1 + momentum, current, -momentum, 0)
        current = updated
    # Use a narrow neighbourhood so a dark stroke does not suppress an adjacent faint stroke.
    # Retain the noise floor and sharpen the transition between coverage levels.
    peak = cv2.dilate(current, np.ones((9, 9), np.uint8))
    alpha = np.minimum(current / np.maximum(6.7 * sigma, 0.50 * peak), 1.0)
    return 255 * (1 - cv2.pow(alpha, 2.65))


def _refine_pen(out, observed, allowed, sigma, blur):
    """Refine small areas of accepted neutral ink. The area limit bounds the processing time."""
    h, w = allowed.shape
    enlarged = cv2.resize(out, (2 * w, 2 * h), interpolation=cv2.INTER_CUBIC)
    patches = cv2.dilate(np.uint8(allowed), np.ones((15, 19), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(patches)
    budget = 18000
    for index in np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1:
        x, y, width, height, _ = stats[index]
        if width * height > budget:
            continue
        region = np.s_[y : y + height, x : x + width]
        mask = allowed[region] & (labels[region] == index)
        if np.count_nonzero(mask) < 6:
            continue
        budget -= width * height
        refined = _fine_coverage(observed[region], sigma, blur)
        # Keep some of the original stroke at junctions. The mask fades
        # at the edge of the pen and never includes marker colours.
        crop = enlarged[2 * y : 2 * (y + height), 2 * x : 2 * (x + width)]
        # Limit lightening near the noise floor to preserve soft, narrow strokes.
        weight = cv2.resize(np.float32(mask), refined.shape[::-1])
        weight *= np.where(refined > crop[:, :, 0], np.float32(0.55), np.float32(0.78))
        crop[:] = np.rint(crop + (refined[:, :, None] - crop) * weight[:, :, None])
    return enlarged


def soften(scan: np.ndarray, colour: float = 0.72) -> np.ndarray:
    """Smooth the steps of enlarged strokes and restore their width and contrast.

    A distant board is enlarged at least twice, which leaves steps along every stroke. The strokes
    are blurred and their edges are then steepened. `colour` is the strength of the marker colours.
    """
    sigma = max(scan.shape[:2]) / 1000
    smooth = cv2.GaussianBlur(scan, (0, 0), sigma)
    scan = cv2.addWeighted(smooth, 1.7, cv2.GaussianBlur(smooth, (0, 0), 2.2 * sigma), -0.7, 0)
    grey = cv2.cvtColor(cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(scan, colour, grey, 1 - colour, 0)


def followed_lighting(
    board: np.ndarray, exclude: np.ndarray | None = None, kept: np.ndarray | None = None
) -> np.ndarray:
    """Estimate the lighting of the bare board and follow the edges of shadows and reflections.

    `board_lighting` is smooth and leaves a bright line along such an edge. Morphological closing
    removes the strokes and preserves the position of the edge.

    `kept` is the current clean board and is supplied while a person is near. The shadow of an arm
    can be as dark as a filled drawing, so only regions that were dark before are treated as
    drawings.
    """
    h, w = board.shape[:2]
    sw, sh = max(8, w // 8), max(8, h // 8)
    small = shrink(board, (sw, sh))
    if exclude is not None and exclude.any() and not exclude.all():
        small = cv2.inpaint(
            small,
            cv2.resize(np.uint8(exclude), (sw, sh), interpolation=cv2.INTER_NEAREST),
            3,
            cv2.INPAINT_TELEA,
        )
    k = max(5, sw // 22) | 1  # Keep the closing window wider than bold ink
    # Morphological closing fills narrow, dark strokes to estimate the board illumination.
    closed = cv2.morphologyEx(
        small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    closed = cv2.medianBlur(closed, 5)
    # Estimate illumination around wide shapes with the luminance or chroma of filled ink.
    wide = cv2.GaussianBlur(
        _without_reflections(cv2.dilate(small, np.ones((k, k), np.uint8))), (0, 0), k
    )
    shade = (np.float32(closed) + 1) / (np.float32(wide) + 1)
    dark = shade.min(axis=2) < 0.5
    if kept is not None:
        before = cv2.morphologyEx(
            cv2.resize(kept, (sw, sh), interpolation=cv2.INTER_AREA),
            cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
        )
        dark &= cv2.dilate(np.uint8(before.min(axis=2) < 150), np.ones((3, 3), np.uint8)) > 0
    drawn = np.float32(dark | (shade.max(axis=2) - shade.min(axis=2) > 0.2))
    drawn = cv2.GaussianBlur(cv2.dilate(drawn, np.ones((3, 3), np.uint8)), (0, 0), 1)[:, :, None]
    light = closed * (1 - drawn) + wide * drawn
    light = cv2.GaussianBlur(light, (0, 0), 1.2)
    # Exclude saturated glare and its halo before estimating ink coverage.
    burnt = cv2.dilate(np.float32(small.min(axis=2) > 235), np.ones((9, 9), np.uint8))
    burnt = cv2.GaussianBlur(burnt, (0, 0), 1.5)[:, :, None]
    light -= cv2.max(light - wide, 0.0) * burnt
    return cv2.resize(np.uint8(light + 0.5), (w, h), interpolation=cv2.INTER_LINEAR)


def _frame_marks(density: np.ndarray) -> np.ndarray:
    """Return marks that belong to the frame of the board and follow the edge of the picture."""
    h, w = density.shape
    rim, start = max(3, round(0.03 * max(h, w))), max(2, round(0.016 * max(h, w)))
    near = np.zeros(density.shape, np.uint8)
    near[:rim] = near[-rim:] = near[:, :rim] = near[:, -rim:] = 1
    ink = np.uint8(density > 0.03)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    x, y, bw, bh, area = stats.T
    left, top, right, bottom = x < start, y < start, x + bw > w - start, y + bh > h - start
    along = np.bincount(labels[near > 0], minlength=len(area)) > 0.9 * area
    # Remove straight frame segments and mask corner hardware. Where writing touches
    # a frame segment, remove only the line itself.
    long = np.maximum(bw, bh) >= 3 * np.minimum(bw, bh)
    thin = np.minimum(bw, bh) <= start
    outside = (left | top | right | bottom) & along
    marks = outside & ((long & thin) | ((left | right) & (top | bottom)))
    marks[0] = False
    joined = outside & long & ~marks
    joined[0] = False
    found = np.uint8(marks[labels])
    if joined.any():
        rest, n = np.uint8(joined[labels]), 2 * rim
        found |= cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((1, n), np.uint8))
        found |= cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((n, 1), np.uint8))
    return cv2.dilate(found, np.ones((3, 3), np.uint8)) > 0


WHITE = 250  # Target luminance of the bare board in natural mode
PEN = 0.095  # Reference marker darkness in normal light, measured in pen_look
GRAIN = 0.0045  # Upper ink coverage near a bare pixel in normal light


def pen_look(
    board: np.ndarray, light: np.ndarray, exclude: np.ndarray | None = None
) -> tuple[float, float] | None:
    """Measure the darkness of the pen and the relative steepness of its edges, or return None.

    The steepness is at least 0.4 in focus and below 0.3 out of focus, for both thin and wide
    strokes. None means that there is too little writing to measure.
    """
    third = np.full((1, 3), 1 / 3, np.float32)
    ink = 1 - cv2.divide(np.float32(board), cv2.max(np.float32(light), 1.0))
    density = cv2.max(cv2.transform(ink, third), 0.0)
    if exclude is not None:
        density[cv2.dilate(np.uint8(exclude), np.ones((9, 9), np.uint8)) > 0] = 0
    m = max(4, board.shape[1] // 30)  # Exclude the board frame
    density = density[m:-m, m:-m]
    soft = cv2.GaussianBlur(density, (0, 0), 1.3)
    noise = np.percentile(cv2.dilate(soft, np.ones((7, 7), np.uint8))[::4, ::4], 20)
    middle = (soft == cv2.dilate(soft, np.ones((5, 5), np.uint8))) & (soft > max(0.03, 2.5 * noise))
    slope = cv2.magnitude(
        cv2.Sobel(density, cv2.CV_32F, 1, 0, scale=1 / 8),
        cv2.Sobel(density, cv2.CV_32F, 0, 1, scale=1 / 8),
    )
    peak = cv2.dilate(density, np.ones((13, 13), np.uint8))
    edge = (slope == cv2.dilate(slope, np.ones((5, 5), np.uint8))) & (peak > max(0.05, 4 * noise))
    edge &= slope > 0.1 * peak
    if min(np.count_nonzero(middle), np.count_nonzero(edge)) < 50:
        return None
    return float(np.median(soft[middle])), float(np.median(slope[edge] / peak[edge]))


def natural(
    board: np.ndarray,
    light: np.ndarray,
    size: tuple[int, int] | None = None,
    blur: float = 1.3,
    amount: float = 1.0,
    shadow: float = 0.06,
    strength: float = 2.2,
) -> np.ndarray:
    """Return the camera picture of the board with even lighting on a white background.

    No strokes are detected or redrawn, so the pens keep their colour and letters stay complete.

    `light` is the appearance of the bare board. One minus board / light is the ink density. The
    density is sharpened according to the camera `blur` in pixels and enlarged to `size`. Sharpening
    the picture itself would also amplify the texture of the bare board.

    A wide mark up to the darkness `shadow` is not treated as ink. `strength` sets the contrast of
    the ink and `amount` sets the sharpening.
    """
    size = size or board.shape[1::-1]
    third = np.full((1, 3), 1 / 3, np.float32)
    # Divide each pixel by its local illumination estimate. Ink coverage is one minus
    # this ratio, so values of 80/200 in light and 40/100 in shadow give the same coverage.
    ink = 1 - cv2.divide(np.float32(board), cv2.max(np.float32(light), 1.0))
    density = cv2.max(cv2.transform(ink, third), 0.0)
    # Exclude the board frame, eraser residue and soft shadows from the ink estimate.
    density[_frame_marks(density)] = 0
    # Suppress broad, faint patterns while retaining narrow or dark strokes.
    k = max(9, round(board.shape[1] / 77) | 1)
    wide = cv2.morphologyEx(
        cv2.GaussianBlur(density, (0, 0), 1),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
    )
    faint = np.clip(2 - wide / shadow, 0, 1)
    density = cv2.max(density - 0.9 * cv2.GaussianBlur(wide * faint, (0, 0), 2), 0.0)
    # Adapt smoothing to the estimated camera noise.
    soft = cv2.GaussianBlur(density, (0, 0), blur)
    # Measure noise in the least-marked fifth of the board. A global median can
    # include writing when the board is densely filled.
    around = cv2.GaussianBlur(cv2.dilate(soft, np.ones((7, 7), np.uint8)), (0, 0), 2)
    grain = float(np.clip(np.percentile(around[::4, ::4], 20) / GRAIN, 1, 4))
    # Restrict sharpening to ink and lower the gain as sensor noise increases.
    stroke = np.clip((cv2.dilate(soft, np.ones((3, 3), np.uint8)) / grain - 0.02) / 0.04, 0, 1)
    sharp = soft + (1 / grain + amount / grain * stroke) * (density - soft)
    # Estimate pigment colour over a wider neighbourhood because camera chroma is
    # sampled more coarsely than luminance. Weight the interior of the stroke most.
    weight = cv2.merge([density + 1e-4] * 3)
    ink = cv2.GaussianBlur(ink * weight, (0, 0), 2.2) / cv2.GaussianBlur(weight, (0, 0), 2.2)
    mean = cv2.max(cv2.transform(ink, third), 0.004)
    trust = np.clip((mean - 0.01) / 0.03, 0, 1)
    colour = 1 + (np.clip(ink / mean[:, :, None], -0.2, 2.6) - 1) * trust[:, :, None]
    # Fade eraser residue gradually using local context to avoid breaking faint letters.
    sharp *= 1 - 0.92 * cv2.exp(-((cv2.max(sharp, 1.4 * around) / (0.035 * grain)) ** 2))
    if size != board.shape[1::-1]:
        step = 0.55 * size[0] / board.shape[1]
        sharp = cv2.resize(sharp, size, interpolation=cv2.INTER_CUBIC)
        sharp = cv2.addWeighted(sharp, 1.15, cv2.GaussianBlur(sharp, (0, 0), step), -0.15, 0)
        colour = cv2.resize(colour, size, interpolation=cv2.INTER_LINEAR)
    # Composite the sampled handwriting onto a uniform board. Use a nonlinear
    # coverage curve to match the contrast of physical pen strokes.
    shade = 1 - cv2.exp(-strength * cv2.max(sharp, 0.0))
    return cv2.convertScaleAbs(cv2.max(1 - colour * cv2.merge([shade] * 3), 0.0), alpha=WHITE)


def room_light(board: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """Restore part of the room lighting to the evenly lit board.

    `paper` is the colour of the bare board in the camera picture. A partial correction looks
    natural. The full colour of a lamp would be too strong.
    """
    tone = np.maximum(paper, 1) / max(paper.max(), 1) * (max(paper.max(), 1) / WHITE) ** 0.5
    tone = np.clip(tone, 0.3, 1) ** 0.6
    return cv2.LUT(board, np.uint8(np.arange(256)[:, None] * tone + 0.5).reshape(1, 256, 3))


def front_objects(scan: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return a mask of large solid objects in front of the board, and a mask of the board frame.

    An object such as a chair or a person enters from the edge of the board. Pen strokes are
    thinner, and filled drawings rarely reach the edge. `raw` distinguishes an object from a
    reflection, which is neutral and bright.
    """
    h, w = scan.shape[:2]
    s = min(1.0, 400 / max(h, w))
    size = (max(8, round(w * s)), max(8, round(h * s)))
    ink = np.uint8(shrink(scan, size).min(axis=2) < 215)
    solid = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    solid = cv2.morphologyEx(
        solid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    if not solid.any():
        return None, None
    # Connect nearby parts of the same object before checking contact with the board edge.
    _, parts = cv2.connectedComponents(cv2.dilate(solid, np.ones((9, 9), np.uint8)))
    m = max(2, round(0.02 * max(size)))
    inner = np.zeros(parts.shape, bool)
    inner[m:-m, m:-m] = True
    touching = np.unique(parts[~inner & (solid > 0)])
    small = shrink(raw, size)
    small = np.float32(small)
    # Use median board brightness as the reference for slowly varying light.
    paper = np.maximum(np.median(small[::4, ::4], axis=(0, 1)), 1)
    tone = small / paper
    value = tone.max(axis=2)
    # Typical shadows retain about 70% of the surrounding surface luminance.
    chroma = (value - tone.min(axis=2)) / np.maximum(value, 1e-3)
    foreign = (value < 0.65) | (chroma > 0.22)
    mask, frame = np.zeros((2, *parts.shape), np.uint8)
    m *= 2
    inner[:] = False
    inner[m:-m, m:-m] = True
    for i in touching[touching > 0]:
        here = (parts == i) & (solid > 0)
        if inner[here].mean() < 0.1:  # Component follows the board frame
            frame |= np.uint8(parts == i)
        elif foreign[here].mean() > 0.5:
            mask |= np.uint8(parts == i)
    return tuple(
        cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) if m.any() else None
        for m in (mask, frame)
    )


def verify_strokes(
    raw: np.ndarray, scan: np.ndarray, *, smudge: float = 6.5, ignore: np.ndarray | None = None
) -> np.ndarray:
    """Remove eraser residue from a cleaned board and restore the colour of faint words.

    Cleaning amplifies faint ink and partly erased ink alike. The darkness of each stroke is
    therefore compared with the average residue in its surroundings. On a used whiteboard, residue
    reached 6 times that level, marker strokes at least 15 times and simulated pencil 7 to 12 times.

    A single pixel of a thin, distant stroke contains too little colour to distinguish red from
    black. The average over a word is reliable, so every word receives one measured hue.

    `ignore` marks people and objects in front, which are neither writing nor residue.
    """
    h, w = scan.shape[:2]
    s = min(1.0, 560 / max(raw.shape[:2]))
    size = (max(8, round(raw.shape[1] * s)), max(8, round(raw.shape[0] * s)))
    b, g, r = cv2.split(shrink(scan, size))
    darkest = cv2.min(cv2.min(b, g), r)
    ink = cv2.threshold(darkest, 224, 1, cv2.THRESH_BINARY_INV)[1]
    coloured = cv2.subtract(cv2.max(cv2.max(b, g), r), darkest) > 40
    if not ink.any():
        return scan
    seen = np.ones(ink.shape, np.float32)
    if ignore is not None and ignore.any():
        seen[cv2.resize(np.uint8(ignore), size, interpolation=cv2.INTER_NEAREST) > 0] = 0
    small = shrink(raw, size).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), 0.9)
    # Use a window wider than a bold stroke. Solid fills still register at their boundaries.
    k = max(9, round(max(size) / 45) | 1)
    light = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))

    def darkness(light):
        """Return the darkness of every pixel relative to the lighting, in its strongest channel."""
        b, g, r = cv2.split(cv2.divide(light - small, cv2.max(light, 1.0)))
        return cv2.max(cv2.max(b, g), r)

    depth = darkness(light)
    narrow = darkness(
        cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((max(7, k // 2 | 1),) * 2, np.uint8))
    )

    n, labels = cv2.connectedComponents(ink)
    ys, xs = np.nonzero(ink)
    owner = labels[ys, xs]
    count = np.bincount(owner, minlength=n)
    first = np.cumsum(count) - count

    def upper(values):  # 90th percentile of every stroke
        """Return the 90th percentile of the values of every stroke."""
        value = values[ys, xs]
        order = np.argsort(owner + np.minimum(value, 0.999), kind="stable")
        top = np.zeros(n, np.float32)
        top[1:] = value[order][first[1:] + (count[1:] * 9) // 10]
        return top

    peak = upper(depth)
    # Estimate residue from areas outside known strokes so faint writing does not
    # raise its own threshold. The estimate varies slowly, so use quarter resolution.
    coarse = (max(8, size[0] // 4), max(8, size[1] // 4))
    window = (coarse[0] // 5 | 1, coarse[1] // 5 | 1)
    dirt = cv2.resize(cv2.min(depth, 0.03), coarse, interpolation=cv2.INTER_AREA)
    clear = cv2.resize(seen, coarse, interpolation=cv2.INTER_NEAREST)
    cy, cx = ys * coarse[1] // size[1], xs * coarse[0] // size[0]
    drop = peak <= 0.045
    for _ in range(2):
        writing = np.zeros(coarse[::-1], np.uint8)
        kept = ~drop[owner]
        writing[cy[kept], cx[kept]] = 1
        rest = np.float32(cv2.dilate(writing, np.ones((k // 2 | 1,) * 2, np.uint8)) == 0) * clear
        share = cv2.boxFilter(rest, -1, window)
        level = cv2.boxFilter(dirt * rest, -1, window) / cv2.max(share, 0.05)
        level = np.bincount(owner, level[cy, cx], n) / np.maximum(count, 1)
        # Allow for the sensor noise floor to preserve faint pencil on a clean board.
        drop = peak < smudge * level - 0.003
    drop[0] = False
    # Large solid shapes have no contrast inside the closing window. Keep them.
    drop &= count < k * k * 4
    # In a window half as wide, pen retains at least 63% of its darkness.
    # Diffuse reflections retain at most 45%.
    drop |= (upper(narrow) < 0.5 * peak) & (peak > 0.01) & (peak < 0.1)
    # Detect frame components that touch and run along the image edge.
    rim = max(3, round(0.035 * max(size)))
    near = np.minimum(np.minimum(xs, size[0] - 1 - xs), np.minimum(ys, size[1] - 1 - ys))
    along = np.bincount(owner, near < rim, n) > 0.9 * count
    touch = np.bincount(owner, near < max(2, round(0.012 * max(size))), n) > 0
    drop |= along & touch
    x0, x1, y0, y1 = (np.zeros(n, int) for _ in range(4))
    x0[:] = y0[:] = max(size)
    np.minimum.at(x0, owner, xs), np.maximum.at(x1, owner, xs)
    np.minimum.at(y0, owner, ys), np.maximum.at(y1, owner, ys)
    tiny = np.maximum(x1 - x0, y1 - y0) < 0.02 * max(size)
    # Remove isolated specks while retaining punctuation close to other ink.
    reach = 2 * round(0.03 * max(size)) + 1
    around = cv2.boxFilter(
        np.float32((ink > 0) & ~drop[labels]),
        -1,
        (reach, reach),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    beside = np.bincount(owner, around[ys, xs], n) / np.maximum(count, 1) - count * ~drop
    drop |= tiny & (beside < 12)
    drop[0] = False
    out = scan
    if drop.any():
        # Remove the soft boundary of the speck where it is farther from retained ink.
        gone = cv2.dilate(np.uint8(drop[labels]), np.ones((5, 5), np.uint8))
        gone[cv2.dilate(np.uint8(~drop[labels] & (ink > 0)), np.ones((3, 3), np.uint8)) > 0] = 0
        out = scan.copy()
        out[cv2.resize(gone, (w, h), interpolation=cv2.INTER_NEAREST) > 0] = 255
        ink[drop[labels]] = 0
        if not ink.any():
            return out

    # Suppress small chromatic fringes inside otherwise neutral strokes.
    _, spots, stats, _ = cv2.connectedComponentsWithStats(np.uint8(coloured & (ink > 0)))
    coloured = (stats[:, cv2.CC_STAT_AREA] >= 20)[spots] & (spots > 0)
    paper = np.float32(cv2.dilate(ink, np.ones((3, 3), np.uint8)) == 0) * seen
    share = cv2.boxFilter(paper, -1, (2 * k + 1,) * 2)
    bare = (
        cv2.boxFilter(small * paper[:, :, None], -1, (2 * k + 1,) * 2)
        / np.maximum(share, 1e-3)[:, :, None]
    )
    darker = bare - small
    absorbed = darker / np.maximum(bare, 1.0)
    # Restore colour only to strokes retained by the luminance pass.
    core = (ink > 0) & ~coloured & (share > 0.05) & (depth > 0.5 * peak[labels])
    # Estimate pigment from short stroke segments to separate touching colours.
    # Use the full stroke or word only when the local sample is too small.
    tile = max(12, round(max(size) / 16))
    gy, gx = np.mgrid[: size[1], : size[0]]
    pieces = labels.astype(np.int64) * 4096 + (gy // tile) * 64 + gx // tile
    _, words = cv2.connectedComponents(cv2.dilate(ink, np.ones((5, k), np.uint8)))
    at = ink > 0  # Exclude rejected strokes
    xs = np.nonzero(at)[1]
    pen_colour = np.zeros((xs.size, 3), np.float32)  # Estimated BGR colour per retained ink pixel
    strength = np.zeros(xs.size, np.float32)
    least, plain = np.full(xs.size, -1), np.ones(xs.size, np.float32)
    sample = core[at]
    absorbed, darker = absorbed[at][sample], darker[at][sample]
    for groups, enough in ((pieces, 45), (labels, 60), (words, 60)):
        _, group = np.unique(groups[at], return_inverse=True)
        m, member = int(group.max()) + 1, group[sample]
        area = np.bincount(member, minlength=m)

        def mean(values, member=member, m=m, area=area):
            """Return the average colour of every pixel group."""
            return (
                np.stack([np.bincount(member, values[:, c], m) for c in range(3)], axis=1)
                / np.maximum(area, 1)[:, None]
            )

        def spread_of(values):
            """Return the strongest channel of each colour and its relative distance from the
            weakest one.
            """
            top = np.maximum(values.max(axis=1), 1e-4)
            return top, (top - values.min(axis=1)) / top

        hue, levels = mean(absorbed), mean(darker)
        top, spread = spread_of(hue)
        # Coarse chroma sampling can make thin black strokes look brown under warm light.
        # Require channel differences in both absolute and relative intensity to infer pigment.
        spread = np.where(
            levels.argmin(axis=1) == hue.argmin(axis=1), np.minimum(spread, spread_of(levels)[1]), 0
        )
        # Blend in colour gradually to avoid flicker around the acceptance threshold.
        amount = np.clip((spread - 0.18) / 0.12, 0, 1) * (top > 0.015) * (area >= enough)
        colour = np.clip(1 - hue / top[:, None], 0, 1)
        colour *= np.minimum(1.4, 0.8 / np.maximum(colour.max(axis=1), 1e-3))[:, None]
        # Use the colour of nearby strokes to support a pale segment with a consistent hue.
        first = least < 0
        leans = (plain > 0.08) & (least == hue.argmin(axis=1)[group])
        take = (amount[group] > strength) & (first | leans)
        pen_colour[take], strength[take] = colour[group[take]], amount[group[take]]
        known = first & (area[group] >= enough)
        least[known], plain[known] = hue.argmin(axis=1)[group[known]], spread[group[known]]
    if strength.any():
        # Extend the colour estimate into antialiased pixels beyond the smaller mask.
        near_ink = cv2.dilate(np.uint8(ink), np.ones((3, 3), np.uint8)) > 0
        weight = cv2.boxFilter(np.float32(ink), -1, (5, 5), normalize=False)
        paint = np.zeros((*ink.shape, 3), np.float32)
        paint[at] = pen_colour * strength[:, None]
        paint = cv2.boxFilter(paint, -1, (5, 5), normalize=False)
        paint /= np.maximum(weight, 1)[:, :, None]
        where = (
            cv2.resize(
                np.uint8(near_ink & (paint.max(axis=2) > 0.02)),
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        where &= cv2.resize(np.uint8(coloured), (w, h), interpolation=cv2.INTER_NEAREST) == 0
        paint = cv2.resize(paint, (w, h), interpolation=cv2.INTER_LINEAR)[where]
        grey = out[where].min(axis=1, keepdims=True).astype(np.float32)
        out = out.copy()
        out[where] = np.uint8(np.rint(grey + (255 - grey) * np.minimum(paint, 1)))
    return out


class Cleaner:
    """Conversion of a rectified BGR board to a clean BGR board with the selected look."""

    PRESETS = (
        "natural",
        "scan",
        "colour",
        "faint",
        "mono",
        "dark",
        "divide",
        "blackhat",
        "adaptive",
        "raw",
    )

    def __init__(self, preset: str = "colour", params: CleanParams | None = None):
        """Create a cleaner for a preset. The live view uses `natural`."""
        self.quality = None
        self.preset = preset
        self.p = params or CleanParams()
        self.last_thresholds = (0, 0)
        self.last_glare_frac = 0.0
        self._pen = None  # Stroke darkness and sharpness measured by pen_look
        self.paper = None  # Observed colour of the bare board
        self.objects = None  # Foreground mask from the previous board sample

    def __call__(
        self,
        board: np.ndarray,
        exclude: np.ndarray | None = None,
        preset: str | None = None,
        kept: np.ndarray | None = None,
    ) -> np.ndarray:
        """Clean one board with the selected look."""
        preset = preset or self.preset
        if preset == "natural":
            return self.natural(board, exclude=exclude, kept=kept)
        if preset == "scan":
            return self.clean(board, exclude=exclude, scan=True)
        if preset in MODES:
            return self.clean(board, MODES[preset], exclude)
        if preset == "faint":
            return enhance_faint(board, exclude)
        if preset == "divide":
            return enhance_divide(board)
        if preset == "blackhat":
            return enhance_blackhat(board)
        if preset == "adaptive":
            return enhance_adaptive(board)
        if preset == "raw":
            return board
        raise ValueError(f"unknown clean preset {preset!r}; choose from {self.PRESETS}")

    def natural(
        self,
        board: np.ndarray,
        size: tuple[int, int] | None = None,
        exclude: np.ndarray | None = None,
        kept: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply the `natural` look and return a board of the given `size`.

        `board` has at least the resolution at which the camera saw it. `kept` is the current clean
        board.
        """
        h, w = board.shape[:2]
        if exclude is not None and exclude.shape != (h, w):
            exclude = cv2.resize(np.uint8(exclude), (w, h), interpolation=cv2.INTER_NEAREST)
        seen = board if board.dtype == np.uint8 else np.uint8(np.clip(board + 0.5, 0, 255))
        # Use foreground proximity to distinguish a narrow arm shadow from a filled drawing.
        near = exclude is not None and exclude.any()
        # Estimate the unmarked surface for illumination normalisation in natural mode.
        light = followed_lighting(seen, exclude, kept if near else None)
        self.paper = np.median(light[::16, ::16], axis=(0, 1))
        # Adjust for reduced contrast and focus within bounded limits. Smooth updates
        # over time so adjacent regions of the saved board retain a consistent appearance.
        look = pen_look(board, light, exclude if near else None)
        if look is not None:
            self._pen = (
                look
                if self._pen is None
                else tuple(0.9 * a + 0.1 * b for a, b in zip(self._pen, look))
            )
        dark, crisp = self._pen or (PEN, 1)
        soft = float(np.clip((0.34 - crisp) / 0.1, 0, 1))
        out = natural(
            board,
            light,
            size,
            blur=1.3 + 1.1 * soft,
            amount=1 + 1.2 * soft,
            shadow=0.25 if near else 0.06,
            strength=2.2 * float(np.clip(PEN / dark, 1, 1.45)),
        )
        self.objects, frame = front_objects(cv2.divide(seen, light, scale=255), seen)
        if frame is not None:
            out[
                cv2.resize(np.uint8(frame), out.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
            ] = WHITE
        if self.objects is not None:
            self.objects = cv2.resize(
                np.uint8(self.objects), out.shape[1::-1], interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        return out

    def _verify(self, raw, scan, exclude):
        """Remove foreground objects, the board frame and eraser residue for the `scan` look."""
        self.objects, frame = front_objects(scan, raw)
        ignore = self.objects
        if ignore is not None or frame is not None:
            scan = scan.copy()
            for wrong in (ignore, frame):
                if wrong is not None:
                    scan[wrong] = 255
        if exclude is not None:
            ignore = exclude > 0 if ignore is None else ignore | (exclude > 0)
        return verify_strokes(raw, scan, ignore=ignore)

    def scan_small(
        self,
        board: np.ndarray,
        native: tuple[int, int],
        exclude: np.ndarray | None = None,
        *,
        output_size: tuple[int, int] | None = None,
        samples: int | None = None,
    ) -> np.ndarray:
        """Separate faint pen and bold marker at the resolution of the camera.

        A single curve with high gain widens thick lines. Local contrast is used for fine strokes,
        and a gentler curve around dark ink prevents halos.
        """
        source = cv2.resize(board, native, interpolation=cv2.INTER_AREA)
        luminance = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype(np.float32)
        small = source if source.dtype == np.uint8 else np.uint8(np.clip(source + 0.5, 0, 255))
        background = small
        mask = None
        if exclude is not None and exclude.any():
            mask = cv2.resize(exclude.astype(np.uint8), native, interpolation=cv2.INTER_NEAREST)
            if not mask.all():
                background = cv2.inpaint(small, mask, 3, cv2.INPAINT_TELEA)
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        light = cv2.morphologyEx(background, cv2.MORPH_CLOSE, disk)
        ref = cv2.GaussianBlur(light, (0, 0), 2.3)
        # Filled shapes wider than the local disk must not become their
        # own lighting reference. Estimate a second background cheaply at
        # quarter size and use it where the local estimate fell into ink.
        coarse = cv2.resize(background, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        diameter = max(5, round(min(coarse.shape[:2]) * 0.18) | 1)
        coarse = cv2.morphologyEx(coarse, cv2.MORPH_CLOSE, np.ones((diameter, diameter), np.uint8))
        coarse = _without_reflections(coarse)
        broad = cv2.resize(coarse, native, interpolation=cv2.INTER_LINEAR)
        gap = cv2.subtract(broad, ref)
        # Diffuse reflection changes the intensity by about 10%. Ink leaves stronger edges.
        filled = (gap > np.maximum(15, 0.14 * broad)).any(axis=2)
        cv2.copyTo(cv2.max(ref, broad), np.uint8(filled), ref)
        norm = cv2.divide(small, ref, scale=255)
        gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
        depth = cv2.bitwise_not(gray)
        glare = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) > (
            cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32) * self.p.glare_ratio
        )
        self.last_glare_frac = float(glare.mean())

        # Measure narrow dark ridges before lighting division rounds away
        # the last few levels of contrast. Keep fractional levels through
        # sharpening and scale both thresholds with local camera noise.
        # A well-aligned dim burst contains fractions of a brightness
        # level. Use them only when the measured noise supports it.
        q = self.quality
        sensitivity = 0.0
        blur = 0.92
        if q is not None:
            dim = np.clip((170 - q.light) / 70, 0, 1)
            sensitivity = float(max(dim, 0.6 if q.limited else 0.0)) if q.glare < 0.025 else 0.0
            if q.edge is not None:
                blur = float(np.clip(1.9 - 3.1 * q.edge, 0.78, 1.24))
        smooth = cv2.GaussianBlur(luminance, (0, 0), 0.74 - 0.1 * sensitivity)
        residual = cv2.absdiff(luminance, cv2.GaussianBlur(luminance, (0, 0), 1.0))
        noise = float(np.median(residual[::2, ::2]))
        ridge = cv2.morphologyEx(
            smooth, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        observed = ridge
        ridge = cv2.addWeighted(ridge, 2.7, cv2.GaussianBlur(ridge, (0, 0), 1.12), -1.7, 0)
        ridge[glare] = 0
        # Keep only strokes connected to an unambiguous peak. Reserve
        # intermediate levels for the sides of strokes and narrow gaps.
        sigma = max(0.39 - 0.15 * sensitivity, noise * (0.9 + 0.34 * sensitivity))
        # Reject early false positives so a noisy acquisition or first sample after
        # occlusion does not leave marks in the saved board.
        if sensitivity > 0:
            # Defocus, moving shadows and compression can leave broad
            # texture even when the single-pixel noise floor looks low.
            texture = cv2.absdiff(smooth, cv2.GaussianBlur(smooth, (0, 0), 2))
            sigma = max(sigma, min(0.55, 1.75 * float(np.median(texture[::2, ::2]))))
        if samples is not None and samples < 8:
            sigma = max(sigma, 0.57 / np.sqrt(max(1, samples)))
        fine = np.uint8(np.clip(ridge * (7.0 / sigma), 0, 255))
        gate = kernels.hysteresis(fine, 23, 56)
        if sensitivity > 0 and sigma < 0.6:
            # Let faint extensions through only beside a clear peak or a
            # run of neighbouring ridges. Isolated texture otherwise turns
            # into spurious letters under the extra gain.
            evidence = cv2.boxFilter(np.uint8(ridge > 1.6), cv2.CV_32F, (17, 9), normalize=False)
            support = np.uint8((ridge >= 4.0) | (evidence >= 19))
            gate[cv2.dilate(support, np.ones((9, 11), np.uint8)) == 0] = 0
        self.last_thresholds = (23, 56)
        levels = np.arange(256)

        # Reject weak isolated specks, retaining dots and accents beside
        # a longer line or a strong stroke.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(gate)
        x, y, width, height, area = stats.T
        support = np.uint8((area[labels] >= 24) & (gate > 0))
        support[fine >= 96] = 1
        nearby = cv2.dilate(support, np.ones((13, 13), np.uint8))
        # Wall shadows follow the paper rim. Drop weak isolated responses
        # confined to it, never crop an entire strip of the writing area.
        rim = min(18, round(min(native) * 0.07))
        peripheral = (
            (x + width < rim) | (y + height < rim) | (x > native[0] - rim) | (y > native[1] - rim)
        )
        peripheral[np.unique(labels[depth > 30])] = False
        gate[(nearby == 0) | peripheral[labels]] = 0

        limited = q is not None and q.limited and sensitivity > 0 and sigma < 0.6
        if limited:
            # Texture near the frame can pass the peak test on a dim sheet.
            # Keep faint parts of grouped writing and isolated strong marks.
            grouped = cv2.dilate(gate, np.ones((7, 11), np.uint8))
            _, groups, boxes, _ = cv2.connectedComponentsWithStats(grouped)
            span = np.maximum(boxes[:, 2] - 10, boxes[:, 3] - 6)
            x, y, w, h, _ = boxes.T
            border = (
                (x + w < 2 * rim)
                | (y + h < 2 * rim)
                | (x > native[0] - 2 * rim)
                | (y > native[1] - 2 * rim)
            )
            weak = border & (span < min(32, round(0.1 * max(native))))
            weak[np.unique(groups[(gate > 0) & (observed > 4.5)])] = False
            gate[weak[groups]] = 0

        # Invert a small blur on ink coverage only. Constrain the estimated
        # ink to be non-negative and stop early to limit noise amplification.
        target = observed - 1.2 * sigma
        pen = cv2.max(target, 0)
        for _ in range(12):
            error = target - cv2.GaussianBlur(pen, (0, 0), blur)
            pen = cv2.max(pen + 1.7 * cv2.GaussianBlur(error, (0, 0), blur), 0)
        # Leave room for the gaps inside closely spaced downstrokes.
        peak = cv2.dilate(pen, np.ones((7, 7), np.uint8))
        pen = cv2.addWeighted(pen, 1.8, cv2.GaussianBlur(pen, (0, 0), 0.95), -0.8, 0)
        # Do not saturate adjacent downstrokes in the higher gain mode.
        ceiling = 0.92 + 0.16 * sensitivity
        pen = np.uint8(np.clip(pen * 255 / np.maximum(9 * sigma, ceiling * peak), 0, 255))
        pen = cv2.bitwise_and(pen, gate)
        if sensitivity > 0 and sigma < 0.6:
            pen = _separate_strokes(smooth, pen, sigma)

        # Strong colour is meaningful even if a yellow stroke is bright.
        coverage = kernels.ink_alpha(norm, self.p.sat_weight)
        bold = cv2.dilate(
            cv2.compare(coverage, max(48, round(16 * sigma)), cv2.CMP_GT),
            np.ones((17, 17), np.uint8),
        )
        # Closing a grainy image raises the estimated background. Scale
        # the marker floor too, or random dark samples turn into specks.
        marker_floor = min(98, max(36, 17 * sigma))
        marker = cv2.LUT(coverage, np.uint8(255 * np.clip((levels - marker_floor) / 103, 0, 1)))
        cv2.copyTo(marker, bold, pen)
        # Bright ink may have almost no luminance ridge. Give it a
        # separate path after the bold marker pass, including near dark ink.
        colour = _scan_colour(norm)
        # Suppress isolated coloured flecks without thinning fine lines.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.compare(colour, 0, cv2.CMP_GT))
        # The edge of a black marker often produces small blue/yellow
        # patches. Preserve tiny accents when they have a strong core.
        area = stats[:, cv2.CC_STAT_AREA]
        flecks = area < 22
        if limited:
            # Weak chroma from a dark marker's fringe or the paper rim
            # should not turn orange when unmixed. Retain long fine lines.
            x, y, w, h, _ = stats.T
            edge = (x + w < rim) | (y + h < rim) | (x > native[0] - rim) | (y > native[1] - rim)
            touches = np.zeros_like(flecks)
            touches[np.unique(labels[bold > 0])] = True
            flecks |= (edge | touches) & (np.maximum(w, h) < 40)
        flecks[np.unique(labels[colour >= 25])] = False
        colour[flecks[labels]] = 0
        tone = cv2.LUT(colour, np.uint8(np.minimum(levels * 24, 255)))
        pen = cv2.max(pen, cv2.min(tone, cv2.convertScaleAbs(coverage, alpha=9)))
        neutral = cv2.compare(colour, 0, cv2.CMP_EQ)
        cv2.copyTo(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), neutral, norm)
        cv2.copyTo(depth, neutral, coverage)
        # On a well-lit small board, use the same measured edge ramp for
        # diagrams and colour strokes. Keep the dim-pen reconstruction
        # everywhere else, including on the weak side of a mixed board.
        # Fade between curves as auto-exposure and noise settle.
        light = float(np.clip((q.light - 125) / 40, 0, 1)) if q is not None else 0.0
        detail = light * float(np.clip((1.5 - sigma) / 0.6, 0, 1))
        if detail:
            # Narrow the shoulder before scaling opacity, leaving the
            # underlying pigment unchanged at coloured intersections.
            sharp = cv2.addWeighted(coverage, 1.5, cv2.GaussianBlur(coverage, (0, 0), 0.9), -0.5, 0)
            tone = _scan_density(sharp, 7, 12, self.p.gamma)
            strong = cv2.bitwise_or(bold, cv2.dilate(colour, np.ones((3, 3), np.uint8)))
            # Reject isolated sensor noise without discarding narrow lines.
            edges = kernels.hysteresis(coverage, 9, 19)
            ramp = cv2.bitwise_and(tone, cv2.bitwise_or(edges, cv2.compare(colour, 0, cv2.CMP_GT)))
            cv2.copyTo(cv2.addWeighted(ramp, detail, pen, 1 - detail, 0), strong, pen)
        out = kernels.compose(norm, coverage, pen, 0.0, 0.01, 1.0, 0)
        size = output_size or board.shape[1::-1]
        grid = scan_grid(native, size)
        if limited and grid != native:
            protected = cv2.dilate(cv2.bitwise_or(colour, bold), np.ones((5, 5), np.uint8))
            allowed = (pen > 0) & (protected == 0) & ~glare
            if mask is not None:
                allowed[cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0] = False
            # Return a fraction of the detail lost to prefiltering. Use
            # signed residuals so a bright gap can separate dark strokes.
            # Only already accepted pen regions receive the correction.
            detail_signal = cv2.addWeighted(smooth, 0.32, luminance, -0.32, 0)
            out = _refine_pen(out, observed + detail_signal, allowed, sigma, blur)
        if detail and grid != native:
            # Restore edge contrast after interpolation on the 2x grid.
            if out.shape[1::-1] != grid:
                out = cv2.resize(out, grid, interpolation=cv2.INTER_CUBIC)
            gain = 0.75 * detail
            out = cv2.addWeighted(out, 1 + gain, cv2.GaussianBlur(out, (0, 0), 1.12), -gain, 0)
        out = self._verify(source, out, mask)
        if size == out.shape[1::-1]:
            return out
        return cv2.resize(out, size, interpolation=cv2.INTER_CUBIC)

    def clean(
        self,
        board: np.ndarray,
        mode: int = 0,
        exclude: np.ndarray | None = None,
        scan: bool = False,
    ) -> np.ndarray:
        """Apply the `scan`, `colour`, `mono` or `dark` look.

        The board is divided by its lighting, the ink is measured, weak specks are removed and the
        remaining ink is drawn on a uniform board.
        """
        p = self.p
        bg = board_lighting(board, exclude)
        norm = cv2.divide(board, bg, scale=255)  # Bare board maps to 255
        if scan:
            # Smooth sensor noise before measuring coverage. Restore local edge
            # contrast without binarising colour markers or their soft edges.
            norm = cv2.GaussianBlur(norm, (3, 3), 0.54)
            soft = cv2.GaussianBlur(norm, (0, 0), 1.6)
            amount = 0.55
            if self.quality is not None and self.quality.edge is not None:
                amount = float(np.clip(1.20 - 2.2 * self.quality.edge, 0.36, 0.85))
            norm = cv2.addWeighted(norm, 1 + amount, soft, -amount, 0)
        alpha = kernels.ink_alpha(np.ascontiguousarray(norm), p.sat_weight)

        if scan:
            # Retain even pale ink where a local colour signal survives
            # smoothing. Only neutral strokes use the luminance curve.
            gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
            # Preserve the antialiased edges of coloured strokes. Otherwise
            # a weak edge can acquire a black outline after contrast gain.
            colour = cv2.dilate(_scan_colour(norm), np.ones((3, 3), np.uint8))
            # Avoid amplifying weak chromatic fringes on black outlines.
            dark = cv2.dilate(cv2.bitwise_not(gray), np.ones((5, 5), np.uint8))
            neutral = cv2.compare(colour, cv2.convertScaleAbs(dark, alpha=0.09), cv2.CMP_LE)
            cv2.copyTo(cv2.bitwise_not(gray), neutral, alpha)
            cv2.copyTo(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), neutral, norm)

        # Suppress weak ink responses near large reflections using a quarter-resolution
        # comparison against the estimated illumination.
        h, w = board.shape[:2]
        g4 = cv2.resize(
            cv2.cvtColor(board, cv2.COLOR_BGR2GRAY),
            (max(8, w // 4), max(8, h // 4)),
            interpolation=cv2.INTER_AREA,
        )
        b4 = cv2.resize(
            cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY),
            (g4.shape[1], g4.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        smooth = cv2.GaussianBlur(
            cv2.resize(b4, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), (0, 0), 4
        )
        smooth = cv2.resize(smooth, (g4.shape[1], g4.shape[0]), interpolation=cv2.INTER_LINEAR)
        glare4 = (
            cv2.GaussianBlur(g4, (0, 0), 1).astype(np.float32)
            > smooth.astype(np.float32) * p.glare_ratio
        )
        self.last_glare_frac = float(glare4.mean())

        # Derive thresholds from the median absolute deviation of the coverage histogram.
        # Include zero-coverage pixels in scan mode so that an evenly lit board supplies a
        # background reference.
        start = 0 if scan else 1
        hist = np.bincount(alpha[::2, ::2].ravel(), minlength=256)[start:].astype(np.float64)
        if hist.sum() > 0:
            cdf = np.cumsum(hist)
            med = start + int(np.searchsorted(cdf, cdf[-1] / 2))
            vals = np.arange(start, 256)
            dev = np.abs(vals - med)
            order = np.argsort(dev, kind="stable")
            mad = float(dev[order][np.searchsorted(np.cumsum(hist[order]), cdf[-1] / 2)])
            lo = int(np.clip(med + p.noise_k * 1.4826 * mad, 7 if scan else p.lo_min, 200))
        else:
            lo = p.lo_min
        hi = int(np.clip(max(lo * 1.6, p.hi_min), lo + 1, 255))
        if scan:
            hi = min(255, max(12, round(1.7 * lo)))
        self.last_thresholds = (lo, hi)
        if glare4.any():
            glare = cv2.resize(
                cv2.dilate(glare4.astype(np.uint8), np.ones((3, 3), np.uint8)),
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            alpha[glare & (alpha < hi)] = 0

        gate = kernels.hysteresis(np.ascontiguousarray(alpha), lo, hi)
        if p.gate_dilate > 1:
            gate = cv2.dilate(
                gate, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.gate_dilate, p.gate_dilate))
            )
        gate = cv2.GaussianBlur(gate, (0, 0), 0.8)
        t_floor = 0.5 * lo / 255.0
        t_full = max(hi * 1.2 / 255.0, 0.14)
        if scan:
            tone = _scan_density(alpha, lo, hi, p.gamma)
            gate = cv2.multiply(gate, tone, scale=1.0 / 255)
            return self._verify(
                board, kernels.compose(norm, alpha, gate, 0.0, 0.01, 1.0, mode), exclude
            )
        return kernels.compose(
            np.ascontiguousarray(norm),
            np.ascontiguousarray(alpha),
            np.ascontiguousarray(gate),
            t_floor,
            t_full,
            p.gamma,
            mode,
        )


class FrameStack:
    """Rolling mean of the last `n` rectified boards.

    The noise of distant boards decreases by about sqrt(n). The mean restarts when a corner moves by
    more than `tol` pixels. Only the cleaner uses it, and person removal uses the live frame. OpenCV
    maintains the 16-bit running sum, so no C++ kernel is needed.
    """

    def __init__(self, n: int = 4, tol: float = 0.5, rolling: bool = False):
        """Create an empty stack of `n` pictures with a corner tolerance of `tol` pixels."""
        self.n, self.tol = n, tol
        self.rolling = rolling  # Compare consecutive frames to tolerate gradual drift
        self.reset()

    def reset(self) -> None:
        """Remove all pictures."""
        self.frames: list[np.ndarray] = []
        self.sum: np.ndarray | None = None
        self.corners: np.ndarray | None = None

    def add(self, board: np.ndarray, corners: np.ndarray) -> None:
        """Add a picture and remove the oldest one when the stack is full."""
        if (
            self.sum is None
            or self.sum.shape != board.shape
            or self.corners is None
            or np.abs(corners - self.corners).max() > self.tol
        ):
            self.reset()
            self.corners = np.array(corners, np.float32)
            self.sum = np.zeros(board.shape, np.uint16)
        if self.rolling:
            self.corners = np.array(corners, np.float32)
        cv2.add(self.sum, board, dst=self.sum, dtype=cv2.CV_16U)
        self.frames.append(board)
        if len(self.frames) > self.n:
            cv2.subtract(self.sum, self.frames.pop(0), dst=self.sum, dtype=cv2.CV_16U)

    def mean(self) -> np.ndarray:
        """Return the average picture, in which random noise is reduced."""
        return cv2.convertScaleAbs(self.sum, alpha=1.0 / len(self.frames))


class StrokeHistory:
    """Rejection of errors in single samples of a distant board.

    The method follows the median of visible samples in lecture-pdf-maker. The complete colour of
    the sample with the median strength is selected. History under a mask is discarded, so the first
    clear sample there is current even after an erasure.
    """

    def __init__(self):
        """Create an empty history."""
        self.reset()

    def reset(self):
        """Remove the stored samples."""
        self.previous = self.older = self.anchor = None
        self.visible = None

    def exclude(self, mask):
        """Discard the stored samples in regions covered by a person."""
        if self.previous is None or mask is None:
            return
        small = cv2.resize(
            np.float32(mask), self.previous[0].shape[1::-1], interpolation=cv2.INTER_AREA
        )
        self.visible[small > 0] = 0

    def update(self, scan, corners):
        """Return the median of the new sample and the two previous ones."""
        if (
            self.previous is None
            or self.previous[0].shape != scan.shape
            or np.max(np.abs(corners - self.anchor)) > 1.0
        ):
            self.reset()
            self.anchor = corners.copy()
            self.visible = np.zeros(scan.shape[:2], np.uint8)
        b, g, r = cv2.split(scan)
        strength = cv2.min(cv2.min(b, g), r)
        result = scan
        if self.older is not None:
            a, first = self.older
            b, second = self.previous
            # Prefer the newest sample on ties. Avoid channel-wise medians
            # which can invent a new hue at a crossing of different pens.
            lo, hi = cv2.min(first, second), cv2.max(first, second)
            median = cv2.min(hi, cv2.max(lo, strength))
            replace = (self.visible >= 2) & (strength != median)
            result = scan.copy()
            cv2.copyTo(a, np.uint8(replace & (first == median)), result)
            cv2.copyTo(b, np.uint8(replace & (second == median)), result)
        self.older, self.previous = self.previous, (scan, strength)
        cv2.add(self.visible, 1, dst=self.visible)
        return result


class SensorStack(FrameStack):
    """Average of the camera pixels of a small board before rectification.

    The crop origin is kept through small adjustments. The crop is copied, so the rest of the camera
    frame is not kept in memory.
    """

    def reset(self):
        """Remove all pictures and the registration reference."""
        super().reset()
        self.origin = None
        self._anchor = self._points = self._average = None
        self._count = self._misses = 0

    def pause(self):
        """Remove all samples and keep only the registration reference for this position."""
        if self.frames:
            self.frames.clear()
            self.sum.fill(0)
        self._average = None
        self._count = 0

    def add(self, frame: np.ndarray, corners: np.ndarray) -> None:
        """Add the region of the camera frame that contains the board."""
        low, high = corners.min(axis=0), corners.max(axis=0)
        if (
            self.origin is None
            or np.abs(corners - self.corners).max() > self.tol
            or (low - self.origin < 3).any()
            or (high - self.origin + 3 >= self.sum.shape[1::-1]).any()
        ):
            self.reset()
            origin = np.maximum(0, np.floor(low).astype(int) - 12)
            right, bottom = np.ceil(high).astype(int) + 12
        else:
            origin = self.origin
            right, bottom = origin + self.sum.shape[1::-1]
        left, top = origin
        super().add(frame[top:bottom, left:right].copy(), corners)
        self.origin = origin

    def _start_burst(self, current, gray):
        """Start a new average and select features in the writing for registration."""
        # Sample features only inside the sheet. A moving background or
        # desktop outside it must not steer registration.
        mask = np.zeros_like(gray)
        cv2.fillConvexPoly(mask, np.int32(self.corners - self.origin), 255)
        mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
        self._points = cv2.goodFeaturesToTrack(gray, 64, 0.025, 7, mask=mask)
        self._anchor = gray
        self._average = current.copy()
        self._misses = 0
        self._count = 1
        return current

    def _offset(self, gray):
        """Return the translation that is supported by well-distributed details on the board.

        The forward-backward check follows OpenCV's lk_track sample. The optical flow never changes
        the tracked corners.
        """
        points = self._points
        if points is None or len(points) < 5:
            return None
        opts = dict(winSize=(15, 15), maxLevel=1)
        end, ok, error = cv2.calcOpticalFlowPyrLK(self._anchor, gray, points, None, **opts)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, self._anchor, end, None, **opts)
        good = (ok & valid).ravel().astype(bool) & (error.ravel() < 12)
        good &= np.max(np.abs(points - back), axis=(1, 2)) < 0.55
        if np.count_nonzero(good) < 5:
            return None
        delta = (end - points)[:, 0]
        shift = np.median(delta[good], axis=0)
        good &= np.max(np.abs(delta - shift), axis=1) < 0.55
        if (
            good.sum() < max(5, len(points) * 0.55)
            or np.max(np.abs(shift)) > 6
            or np.ptp(points[good, 0], axis=0).max() < 0.2 * max(gray.shape)
        ):
            return None
        return np.median(delta[good], axis=0)

    def float_mean(self) -> np.ndarray:
        """Combine overlapping groups of samples on a fixed grid for small, faint ink."""
        current = self.sum.astype(np.float32) / len(self.frames)
        if max(current.shape[:2]) > 640:
            return current
        gray = cv2.cvtColor(self.mean(), cv2.COLOR_BGR2GRAY)
        if self._anchor is None:
            return self._start_burst(current, gray)
        shift = self._offset(gray)
        if shift is None:
            # A partial cover can hide enough features to defeat flow.
            # Allow a few samples for the old writing to reappear.
            self._misses += 1
            if self._points is None or self._misses >= 8:
                return self._start_burst(current, gray)
            self._average = None
            return current
        self._misses = 0
        if np.max(np.abs(shift)) > 0.06:
            matrix = np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]])
            current = cv2.warpAffine(
                current,
                matrix,
                gray.shape[::-1],
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
        # Restart changed patches immediately. Otherwise a moving sleeve
        # would linger in the average after the live motion mask clears.
        if self._average is None:
            self._average = current.copy()
            self._count = 1
            return current
        diff = cv2.absdiff(self._average, current)
        changed = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY) > 6
        if changed.mean() > 0.05:
            self._average = current.copy()
            self._count = 1
            return current
        # A dim steady board benefits from a longer effective exposure.
        # Large changes and moving patches above still supersede history.
        limit = 14 if np.mean(gray[::8, ::8]) < 125 else 8
        self._count = min(self._count + 1, limit)
        cv2.accumulateWeighted(current, self._average, 1.0 / self._count)
        if changed.any():
            mask = cv2.dilate(changed.astype(np.uint8), np.ones((7, 7), np.uint8))
            cv2.copyTo(current, mask, self._average)
        return self._average


def native_size(
    corners: np.ndarray, size: tuple[int, int], limit: float = 0.5
) -> tuple[int, int] | None:
    """Return the board size (w, h) at the resolution of the camera, or None.

    None means that the camera resolves at least `limit` of the board image size, so the resolution
    of the camera is not the limiting factor.
    """
    q = np.asarray(corners, np.float64)
    w = max(np.hypot(*(q[1] - q[0])), np.hypot(*(q[2] - q[3])))
    h = max(np.hypot(*(q[3] - q[0])), np.hypot(*(q[2] - q[1])))
    scale = max(w / size[0], h / size[1])
    return (
        (max(8, round(size[0] * scale)), max(8, round(size[1] * scale))) if scale < limit else None
    )


def deblur(
    board: np.ndarray, native: tuple[int, int], sigma: float = 1.2, iterations: int = 15
) -> np.ndarray:
    """Reduce the camera blur of a board that covers few camera pixels.

    The board is reduced to its size in the camera picture (`native`), processed with
    Richardson-Lucy deconvolution for a Gaussian blur of `sigma` camera pixels and enlarged again.
    The input should be an average of several frames, because the method also amplifies noise.

    Real-ESRGAN x4 was evaluated as an alternative. It sharpened bold strokes further, but removed
    faint ones and required 0.7 s per frame.
    """
    # Apply 15 Richardson–Lucy iterations. Blur the current estimate, compare it
    # with the observation and use the residual ratio to update the estimate.
    small = cv2.resize(board, native, interpolation=cv2.INTER_AREA).astype(np.float32) + 1.0
    est = small.copy()
    for _ in range(iterations):
        est *= cv2.GaussianBlur(
            small / (cv2.GaussianBlur(est, (0, 0), sigma) + 1e-3), (0, 0), sigma
        )
    out = np.clip(est - 1.0, 0, 255).astype(np.uint8)
    return cv2.resize(out, (board.shape[1], board.shape[0]), interpolation=cv2.INTER_CUBIC)


def enhance_faint(board: np.ndarray, exclude: np.ndarray | None = None) -> np.ndarray:
    """Increase the contrast of faint writing, such as pencil, a thin pen or a distant board.

    The lighting is removed and the ink range is stretched by a factor of at most 8, while the bare
    board stays white. The percentile stretch is adapted from contrast_stretch in
    santhalakshminarayana/whiteboard-image-enhance.
    """
    norm = cv2.divide(board, board_lighting(board, exclude), scale=255)
    g = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    white = float(np.percentile(g[::4, ::4], 50)) - 2.0
    black = min(float(np.percentile(g[::4, ::4], 0.5)), white - 32.0)
    lut = np.clip((np.arange(256) - black) * 255.0 / (white - black), 0, 255).astype(np.uint8)
    out = cv2.LUT(norm, lut)
    # Map near-white pixels to pure white to remove residual chroma noise.
    cv2.copyTo(np.full_like(out, 255), cv2.compare(cv2.LUT(g, lut), 215, cv2.CMP_GT), out)
    return out


# Baseline enhancement methods


def _kernel(img: np.ndarray, frac: float = 0.03) -> np.ndarray:
    """Return a round structuring element that is proportional to the image size."""
    k = max(15, int(frac * max(img.shape[:2])) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def enhance_divide(board: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """Divide by a background from a large morphological closing and stretch the contrast."""
    small = cv2.resize(board, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, _kernel(small, 0.06))
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    bg = cv2.resize(bg, (board.shape[1], board.shape[0]), interpolation=cv2.INTER_LINEAR)
    norm = np.clip(cv2.divide(board.astype(np.float32), bg.astype(np.float32) + 1e-3), 0, 1)
    out = 1.0 - np.clip((1.0 - norm) * 1.8 * gain, 0, 1)
    return (out * 255).astype(np.uint8)


def enhance_blackhat(board: np.ndarray) -> np.ndarray:
    """Extract thin dark strokes with a black-hat transform and Otsu's threshold, in black and
    white.
    """
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _kernel(gray, 0.02))
    _, ink = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return cv2.cvtColor(255 - ink, cv2.COLOR_GRAY2BGR)


def enhance_adaptive(board: np.ndarray) -> np.ndarray:
    """Apply an adaptive Gaussian threshold, the simplest method for comparison."""
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
    return cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
