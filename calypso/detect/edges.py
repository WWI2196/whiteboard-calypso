"""Board detection from edges, without markers.

    Canny edges, with a low-threshold Canny and an Otsu mask as alternatives
    -> contours -> convex hull -> the four hull sides that explain the board best
    -> intersection of the sides -> refinement at full resolution

Candidates are ranked by side support, fill and resemblance to a board. The last factor examines the
surface: it is bright, has little texture, is not overexposed, has no bar across it, has a plausible
shape and contains some writing. This rejects doors, posters and windows. The criteria follow Zhang
and He (2007) and the related patents US 9875533 and US 9002106.

The sides are intersected, so a corner behind a person is recovered from its two visible sides.
Every candidate must have a brightness step across its sides and must not follow the image border.
These two checks and the Otsu mask are adapted from Ryker32/Olympus_Whiteboard (see
references/CREDITS.md).

Side support and edge refinement run in the C++ core when it is installed.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np

from ..geometry import board_pose, estimate_aspect, line_through, order_corners, shrink
from ..native import kernels

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def whiteness(bgr: np.ndarray) -> np.ndarray:
    """Return brightness minus chroma, the difference between the strongest and weakest channel.

    Under warm light, a beige wall can be as bright as a white board but remains more coloured. The
    chroma measure follows Olympus_Whiteboard.
    """
    b, g, r = cv2.split(bgr)
    chroma = cv2.subtract(cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r))
    return cv2.subtract(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), chroma)


def colour_distance(bgr: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    """Return the distance of every pixel from the Lab colour `ab`, independent of brightness.

    `ab` uses OpenCV's offset of 128. A lit wall can be as bright and pale as the board, while the
    white balance of the camera still gives the two surfaces different tints.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    a = cv2.subtract(lab[:, :, 1], ab[0], dtype=cv2.CV_32F)
    b = cv2.subtract(lab[:, :, 2], ab[1], dtype=cv2.CV_32F)
    return cv2.magnitude(a, b)


def _stretched(
    img: np.ndarray, lo: float, hi: float, floor: float
) -> tuple[np.ndarray, float, float]:
    """Increase the contrast so that `lo` maps to 0 and `hi` to 255."""
    gain = 255.0 / max(hi - lo, floor)
    return cv2.convertScaleAbs(img, alpha=gain, beta=-lo * gain), gain, lo


def _neutrality(frame: np.ndarray) -> np.ndarray:
    """Return an image in which neutral surfaces are bright and coloured surfaces are dark."""
    # Use relative chroma because a pale sheet can be darker than a nearby warm wall.
    saturation = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1]
    return cv2.subtract(255, cv2.multiply(saturation, 1.65))


def _fallbacks(small: np.ndarray):
    """Return alternative images for a board that is not visible in the grey image.

    Each entry contains the reduced image and a function that creates the full-resolution image.
    """
    wh = cv2.GaussianBlur(whiteness(small), (5, 5), 0)
    wlo, whi = np.percentile(wh[::4, ::4], (1, 99))
    w_img, wg, wb = _stretched(wh, wlo, whi, 16.0)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    ab = (
        float(np.median(lab[::4, ::4, 1])),
        float(np.median(lab[::4, ::4, 2])),
    )  # Wall chroma in Lab space
    cd = cv2.GaussianBlur(colour_distance(small, ab), (5, 5), 0)
    clo, chi = np.percentile(cd[::4, ::4], (1, 99.5))
    c_img, cg, cb = _stretched(cd, clo, chi, 4.0)
    variants = [
        (w_img, lambda f: cv2.convertScaleAbs(whiteness(f), alpha=wg, beta=-wb * wg)),
        (c_img, lambda f: cv2.convertScaleAbs(colour_distance(f, ab), alpha=cg, beta=-cb * cg)),
    ]
    if np.median(wh[::4, ::4]) < 130:
        variants.append((cv2.GaussianBlur(_neutrality(small), (5, 5), 0), _neutrality))
    return variants


def _inside_frame(quad: np.ndarray, width: int, height: int) -> bool:
    """Return whether all corners are inside the frame with a small margin."""
    margin = max(2, round(min(width, height) * 0.01))
    return bool(
        quad.min() >= margin
        and quad[:, 0].max() < width - margin
        and quad[:, 1].max() < height - margin
    )


def _search(
    gray: np.ndarray,
    min_area_frac: float,
    step: float,
    aspect: float | None,
    bright_mask: bool = False,
    min_likeness: float = 0.0,
    colour: np.ndarray | None = None,
    pad: float = 0.0,
):
    """Return the best candidate in a reduced, smoothed grey image: (quad, score, rank).

    The rank is the score multiplied by the board likeness. Without a candidate, the result is
    (None, 0, 0).
    """
    sh, sw = gray.shape
    frame_area = float(sh * sw)
    offset = max(3.0, 0.01 * sw)

    # Estimate Canny thresholds from the median luminance to adapt to room lighting.
    # The low threshold admits weak responses connected to a strong edge.
    med = float(np.median(gray))
    k3 = np.ones((3, 3), np.uint8)
    canny = cv2.dilate(
        cv2.Canny(gray, int(max(0, 0.66 * med)), int(min(255, 1.33 * med))), k3, iterations=2
    )
    # Fixed low thresholds retain low-contrast board edges that adaptive thresholds can miss.
    canny_low = cv2.dilate(cv2.Canny(gray, 20, 60), k3, iterations=2)
    # Use Otsu's threshold to propose contours around bright regions.
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    masks = [(canny, cv2.RETR_LIST), (canny_low, cv2.RETR_LIST), (otsu, cv2.RETR_EXTERNAL)]
    if bright_mask:
        # When dark foreground dominates, a higher threshold isolates the brightest surfaces.
        top = float(np.percentile(gray[::2, ::2], 99.5))
        masks.append(
            (
                cv2.morphologyEx(
                    np.uint8(gray > med + 0.5 * (top - med)) * 255,
                    cv2.MORPH_OPEN,
                    np.ones((7, 7), np.uint8),
                ),
                cv2.RETR_EXTERNAL,
            )
        )

    ref_bright = float(np.percentile(gray[::4, ::4], 95))
    best, best_score, best_rank = None, 0.0, 0.0
    # Keep the six largest contours from each mask. Strong background edges can
    # dominate Canny while the board remains visible in a luminance mask.
    for mask, mode in masks:
        contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
            if cv2.contourArea(c) < min_area_frac * frame_area:
                break
            # The convex hull bridges gaps where a foreground object covers part of a board edge.
            hull = cv2.convexHull(c)
            hx, hy = hull[:, 0, 0], hull[:, 0, 1]
            # Reject contours dominated by the image boundary.
            if np.count_nonzero((hx <= 2) | (hy <= 2) | (hx >= sw - 3) | (hy >= sh - 3)) > 2:
                continue
            # Intersect the four candidate side lines to recover the corners.
            quad, score = _quad_from_hull(
                hull, gray, frame_area, min_area_frac, offset, step, mixed=pad > 0
            )
            if quad is None:
                continue
            # Reserve space for brightness samples on both sides of each corner.
            # This rejects gaps between foreground objects that close at the image boundary.
            if not _inside_frame(quad, sw, sh):
                continue
            if pad and not _mostly_inside(quad - pad, sw - 2 * pad, sh - 2 * pad):
                continue
            # Score the candidate surface to distinguish the board from doors and windows.
            like = board_likeness(gray, quad, ref_bright, aspect)
            if like < min_likeness or (
                colour is not None and like < 0.6 and _dark_and_coloured(colour, quad)
            ):
                continue
            if pad and not plain_surface(colour, quad):
                continue
            # Rank candidates by edge support and surface appearance.
            rank = score * like
            if bright_mask:
                # Measure edge support 2 px from the boundary to reject diffuse reflections.
                # Observed support was 0.62–1.0 for paper and 0.42–0.56 for reflected light.
                rank *= float(kernels.side_support(gray, quad, 2.0, 6.0, 48).mean())
            if pad and not _inside_frame(quad - pad, sw - 2 * pad, sh - 2 * pad):
                rank *= 0.7  # Prefer support on all four sides
            if rank > best_rank:
                best, best_score, best_rank = quad, score, rank
    return best, best_score, best_rank


def _quad_from_hull(
    hull: np.ndarray,
    gray: np.ndarray,
    frame_area: float,
    min_area_frac: float,
    offset: float,
    step: float,
    mixed: bool = False,
):
    """Return the best-supported quadrilateral formed by four sides of the hull."""
    # Simplify the outline to a few straight sides.
    peri = cv2.arcLength(hull, True)
    poly = cv2.approxPolyDP(hull, 0.01 * peri, True).reshape(-1, 2).astype(np.float64)
    n = len(poly)
    if n < 4 or n > 14:
        return None, 0.0
    sides = [(poly[i], poly[(i + 1) % n]) for i in range(n)]
    lengths = np.array([np.linalg.norm(b - a) for a, b in sides])
    lines_all = [line_through(*s).tolist() for s in sides]
    hull_area = cv2.contourArea(hull)
    h, w = gray.shape
    best, best_score = None, 0.0
    # Try every group of four sides.
    for combo in itertools.combinations(range(n), 4):
        if lengths[list(combo)].min() < 0.06 * peri:
            continue
        # Intersect adjacent lines in homogeneous coordinates to recover corners under occlusion.
        lines = [lines_all[i] for i in combo]
        quad = []
        for k in range(4):
            # Inline the cross product. Profiling attributed 40% of search time to np.cross.
            (a, b, c), (d, e, f) = lines[k], lines[(k + 1) % 4]
            z = a * e - b * d
            if abs(z) < 1e-9:
                break
            quad.append(((b * f - c * e) / z, (c * d - a * f) / z))
        if len(quad) != 4:
            continue
        quad = np.float32(quad)
        if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
            continue
        # Allow corners just outside the image and reject distant intersections.
        if (quad < [-0.1 * w, -0.1 * h]).any() or (quad > [1.1 * w, 1.1 * h]).any():
            continue
        q_area = cv2.contourArea(quad)
        if q_area < min_area_frac * frame_area or hull_area / q_area < 0.75:
            continue
        # Measure inside-to-outside contrast at 48 points per side.
        support = kernels.side_support(gray, quad, offset, step, 48)
        if mixed and support.min() < 0.35 and np.count_nonzero(support >= 0.5) >= 2:
            # Allow reversed contrast when a shaded board borders a brighter surface.
            support = np.maximum(
                support, kernels.side_support(cv2.bitwise_not(gray), quad, offset, step, 48)
            )
        if support.min() < 0.35:
            continue
        score = float(support.mean()) * (hull_area / q_area)
        if score > best_score:
            best, best_score = quad, score
    return best, best_score


_PW, _PH = 64, 48
_PATCH = np.float32([[0, 0], [_PW, 0], [_PW, _PH], [0, _PH]])


def board_likeness(
    gray: np.ndarray, quad: np.ndarray, ref_bright: float, aspect: float | None = None
) -> float:
    """Rate how closely the inside of `quad` resembles a whiteboard, from 0 to about 1.6.

    `ref_bright` is the 95th percentile of the frame brightness. `aspect` is the known shape of the
    board.
    """
    q = order_corners(np.float32(quad))
    c = q.mean(axis=0)
    inner = (c + 0.85 * (q - c)).astype(np.float32)  # Exclude the board boundary
    patch = cv2.warpPerspective(
        gray, cv2.getPerspectiveTransform(inner, _PATCH), (_PW, _PH), flags=cv2.INTER_AREA
    )
    # Compare board brightness with the brightest regions in the frame.
    med = float(np.median(patch))
    bright = min(1.0, med / max(ref_bright, 1.0)) ** 2
    # Use the Laplacian to penalise textured regions such as posters and shelves.
    texture = float((np.abs(cv2.Laplacian(patch, cv2.CV_16S)) > 24).mean())
    smooth = float(np.exp(-texture / 0.3))
    # Penalise saturation and elongated dark components typical of windows.
    blown = float((patch >= 250).mean())
    not_window = 1.0 - 0.7 * min(1.0, max(0.0, blown - 0.4) / 0.4)
    dark = patch < 0.75 * med
    inner_cols, inner_rows = dark[:, 4:-4].mean(axis=0), dark[4:-4, :].mean(axis=1)
    # A dark stripe spanning the candidate can be a window bar.
    if max(inner_cols.max(), inner_rows.max()) > 0.9:
        not_window *= 0.4
    # Sparse dark strokes; busy pictures are already penalised by texture.
    writing = 1.25 if 0.004 < dark.mean() < 0.2 else 1.0
    h, w = gray.shape
    # Use the aspect ratio to penalise narrow candidates such as doors.
    a, _ = estimate_aspect(q, (w, h))
    if a is None:
        return 0.0
    elif aspect is not None:
        shape = float(np.exp(-2.0 * abs(np.log(a / aspect))))
    else:
        # Door candidates are often near a 0.4 width-to-height ratio.
        shape = 1.0 if 0.7 <= a <= 3.5 else 0.3
    size = float(np.clip((cv2.contourArea(q) / (w * h) / 0.05) ** 0.15, 0.7, 1.3))
    return bright * smooth * not_window * shape * size * writing


def _dark_and_coloured(bgr: np.ndarray, quad: np.ndarray) -> bool:
    """Return whether the surface is strongly coloured and darker than half of the room brightness.

    This identifies wooden doors and cupboards. The measured chroma and relative brightness were
    0.64 and 0.30 for a cupboard, 0.51 and 0.96 for paper under a lamp, and 0.10 and 0.59 for a
    whiteboard. Both limits must be exceeded, so a green chalkboard is accepted.
    """
    patch = cv2.warpPerspective(
        bgr, cv2.getPerspectiveTransform(order_corners(np.float32(quad)), _PATCH), (_PW, _PH)
    )
    value = patch[6:-6, 6:-6].max(axis=2).astype(np.float32)
    chroma = value - patch[6:-6, 6:-6].min(axis=2)
    room = np.percentile(bgr[::4, ::4].max(axis=2), 95)
    return bool(np.median(chroma / np.maximum(value, 1)) > 0.55 and np.median(value) < 0.5 * room)


def plain_surface(bgr: np.ndarray, quad: np.ndarray) -> bool:
    """Apply stricter checks to a weak candidate: pale, evenly lit and not viewed at a grazing
    angle.

    The chroma of a whiteboard in a furnished room was 0.02 to 0.10. An arm, wood and curtains
    reached 0.35 to 0.62.
    """
    q = order_corners(np.float32(quad))
    patch = cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(q, _PATCH), (_PW, _PH))[5:-5, 5:-5]
    value = patch.max(axis=2).astype(np.float32)
    chroma = np.median((value - patch.min(axis=2)) / np.maximum(value, 1))
    even = np.mean(value >= 0.72 * np.percentile(value, 75))
    pose = board_pose(q, (bgr.shape[1], bgr.shape[0]))
    return bool(chroma < 0.34 and even > 0.85 and pose is not None and pose.angle_deg < 70)


def _trim(gray: np.ndarray, quad: np.ndarray):
    """Exclude the rail of a stand from the outline.

    A rail below the board can be as bright as the board. A side is moved inwards to the end of the
    bright surface when that end is a straight line, which excludes the outline of a person. Return
    (quad, support), or None when nothing changed.
    """
    w, h = 192, 144
    q, offset = order_corners(np.float32(quad)), max(3.0, 0.01 * gray.shape[1])
    trimmed = False
    for side in range(4):
        # In each column, locate the transition from the board surface to the darker rail.
        turned = np.roll(q, side, axis=0)
        H = cv2.getPerspectiveTransform(turned, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        patch = cv2.warpPerspective(gray, H, (w, h))
        pale = np.uint8(patch >= 0.72 * np.median(patch))
        pale = cv2.morphologyEx(pale, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))[
            h * 2 // 3 :
        ]  # Close narrow gaps left by pen strokes
        x = np.flatnonzero(pale[0] & (pale.min(axis=0) == 0))
        if len(x) < 0.3 * w:
            continue
        y = pale[:, x].argmin(axis=0) + h * 2 // 3
        vx, vy, x0, y0 = cv2.fitLine(
            np.float32(np.stack([x, y], 1)), cv2.DIST_HUBER, 0, 0.01, 0.01
        ).ravel()
        if abs(vx) < 0.7:
            continue
        on = np.abs(y0 + (x - x0) * vy / vx - y) < 2
        ends = y0 + (np.float32([0, w]) - x0) * vy / vx
        if on.mean() < 0.75 or h - ends.min() < 0.04 * h:
            continue
        # Exclude stand posts by measuring only between the candidate corners.
        first, last = x[on].min(), x[on].max() + 1
        for left, right in (
            (first if first < 0.08 * w else 0, last if last > 0.92 * w else w),
            (0, w),
        ):
            at = np.float32(
                [[[left, y0 + (left - x0) * vy / vx], [right, y0 + (right - x0) * vy / vx]]]
            )
            new = turned.copy()
            new[3], new[2] = cv2.perspectiveTransform(at, np.linalg.inv(H))[0]
            if (
                cv2.isContourConvex(new)
                and kernels.side_support(gray, new, offset, 12.0, 48)[1:].min() >= 0.6
            ):
                q, trimmed = np.roll(new, -side, axis=0), True
                break
    if not trimmed:
        return None
    return q, float(kernels.side_support(gray, q, offset, 12.0, 48).mean())


def _refine_colour(frame: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    """Refine faint paper edges from chroma profiles perpendicular to each side.

    Brightness is ignored so that dark writing near an edge cannot attract the corner. All four
    sides must be supported.
    """
    span = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1).min()
    radius = min(64, round(0.29 * span))
    if radius < 16:
        return None
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    t = np.linspace(0.11, 0.89, 72, dtype=np.float32)[:, None]
    lines = []
    for a, b in zip(quad, np.roll(quad, -1, axis=0)):
        normal = (b - a)[::-1] * np.float32([-1, 1])
        normal /= np.linalg.norm(normal)
        points = a + (b - a) * t
        locations = points[:, None, :] + offsets[None, :, None] * normal
        samples = cv2.remap(
            frame, locations, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        colour = cv2.GaussianBlur(samples.astype(np.float32), (7, 3), 1.5)
        colour -= colour.mean(axis=2, keepdims=True)
        delta = np.median(colour[:, -6:] - colour[:, :6], axis=(0, 1))
        step = np.linalg.norm(delta)
        if step < 5:
            return None
        profile = colour @ (delta / step)
        outside = np.median(profile[:, :6], axis=1, keepdims=True)
        inside = np.median(profile[:, -6:], axis=1, keepdims=True)
        profile = np.clip((profile - outside) / step, 0, 1)
        # Reward a sustained transition centred on the half-height point.
        diff = profile[:, 20:] - profile[:, :-20] - 0.9 * np.abs(profile[:, 10:-10] - 0.5)
        valid = (diff.max(axis=1) > 0.35) & ((inside - outside).ravel() > 0.4 * step)
        if valid.sum() < 36:
            return None
        pts = locations[np.arange(len(points)), diff.argmax(axis=1) + 10][valid]
        vx, vy, x, y = cv2.fitLine(pts, cv2.DIST_WELSCH, 1.5, 0.01, 0.01).ravel()
        inliers = np.abs((pts - [x, y]) @ np.float32([vy, -vx])) < 7
        if inliers.sum() < 36:
            return None
        vx, vy, x, y = cv2.fitLine(pts[inliers], cv2.DIST_WELSCH, 1.5, 0.01, 0.01).ravel()
        lines.append([-vy, vx, x * vy - y * vx])
    intersections = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.min(np.abs(intersections[:, 2])) < 0.12:
        return None
    result = intersections[:, :2] / intersections[:, 2:]
    if (
        not cv2.isContourConvex(result)
        or np.linalg.norm(result - quad, axis=1).max() > 1.5 * radius
    ):
        return None
    return result


def find_board_edges(
    frame: np.ndarray,
    min_area_frac: float = 0.03,
    work_width: int = 640,
    step: float = 12.0,
    refine: bool = True,
    aspect: float | None = None,
) -> tuple[np.ndarray | None, float]:
    """Return the board corners in frame pixels and a score from 0 to 1, or (None, 0).

    `aspect` is the known width-to-height ratio, which is used for ranking.
    """
    return find_ranked(frame, min_area_frac, work_width, step, refine, aspect)[:2]


def find_ranked(
    frame: np.ndarray,
    min_area_frac: float = 0.03,
    work_width: int = 640,
    step: float = 12.0,
    refine: bool = True,
    aspect: float | None = None,
    pad: int = 0,
) -> tuple[np.ndarray | None, float, float]:
    """Return the result of find_board_edges with its rank, which allows two results to be compared.

    `pad` is the width of the border added by find_board_second_look.
    """
    h, w = frame.shape[:2]
    # Downsample before contour search to reduce processing time.
    scale = work_width / w if w > work_width else 1.0
    small = shrink(frame, (round(w * scale), round(h * scale))) if scale != 1.0 else frame
    gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # Suppress sensor noise before edge detection.
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    # Use CLAHE in low light so fixed thresholds still apply. It recovered 52 of 60
    # very dim tuning scenes versus 45 with a global stretch. Keep the stretch as
    # a fallback because local equalisation can fragment small boards.
    lo, hi = np.percentile(gray[::4, ::4], (1, 99))
    variants = [gray]
    if hi < 160:
        variants = [
            _CLAHE.apply(gray),
            cv2.convertScaleAbs(
                gray, alpha=255.0 / max(hi - lo, 16.0), beta=-lo * 255.0 / max(hi - lo, 16.0)
            ),
        ]
    n_gray = len(variants)
    best, best_score, best_rank, won, extra = None, 0.0, 0.0, -1, []
    i = 0
    while i < len(variants):
        g = variants[i]
        fallback = i >= n_gray
        # Compare weak luminance candidates with chroma-based candidates. This retains
        # small sheets while rejecting patches of reflected light that appear white.
        q, sc, rank = _search(
            np.ascontiguousarray(g),
            min(min_area_frac, 0.02) if fallback else min_area_frac,
            step,
            aspect,
            bright_mask=fallback,
            min_likeness=0.3 if pad else 0.15 if fallback else 0.0,
            pad=pad * scale,
            colour=small if small.ndim == 3 else None,
        )
        # A saturated board can score poorly on appearance even with
        # four clear sides. A colour-only rival must have comparable
        # edge support before it can displace that outline.
        comparable = not fallback or won >= n_gray or sc >= 0.9 * best_score
        if q is not None and comparable and rank > best_rank:
            best, best_score, best_rank, won = q, sc, rank, i
        i += 1
        if i == n_gray and small.ndim == 3 and (best is None or best_rank < 0.4):
            # Try whiteness and chroma when the sheet and wall have similar luminance.
            extra = _fallbacks(small)
            variants += [img for img, _ in extra]
        elif best is not None and won < n_gray and best_rank >= 0.4:
            break
    if best is None:
        return None, 0.0, 0.0
    # Trim the stand rail if it is included in the detected quadrilateral.
    trimmed = _trim(variants[won], best) if won < n_gray else None
    if trimmed is not None:
        best, best_score = trimmed[0], max(best_score, trimmed[1])
    # Map corners to full-resolution camera coordinates in TL, TR, BR, BL order.
    quad = order_corners(best / scale)
    if refine:
        if won >= n_gray:
            refined = _refine_colour(frame, quad)
            if refined is not None and _inside_frame(refined, w, h):
                return refined, best_score, best_rank
        if frame.ndim == 2:
            full = frame
        elif won >= n_gray:  # Use the same contrast stretch so low-contrast edges pass refinement
            full = extra[won - n_gray][1](frame)
        else:
            full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # At full resolution, sample 60 points per side and fit lines with Huber loss.
        # Intersections of the fitted lines give the refined corners.
        g = np.ascontiguousarray(cv2.GaussianBlur(full, (5, 5), 0).astype(np.float32))
        # On small sheets a full search window can extend into the first
        # line of writing. Limit it by the shortest side of the candidate.
        shortest = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1).min()
        radius = max(8, min(int(7 / scale), round(0.055 * shortest)))
        refined = kernels.refine_quad(g, np.ascontiguousarray(quad, np.float32), radius, 60, 8.0)
        if refined is not None:
            quad = np.asarray(refined, np.float32)
    return (quad, best_score, best_rank) if _inside_frame(quad, w, h) else (None, 0.0, 0.0)


def _touching(quad: np.ndarray, width: float, height: float) -> dict:
    """Return the corners at each edge of the frame: left, right, top and bottom."""
    m = 0.025 * min(width, height)
    x, y = quad[:, 0], quad[:, 1]
    return {"left": x < m, "right": x > width - m, "top": y < m, "bottom": y > height - m}


def cut_side(quad: np.ndarray, width: int, height: int) -> str | None:
    """Return the edge of the frame that cuts off the board, or None."""
    sides = _touching(quad, width, height)
    name = max(sides, key=lambda k: np.count_nonzero(sides[k]))
    return name if sides[name].any() else None


def _mostly_inside(quad: np.ndarray, width: float, height: float) -> bool:
    """Return whether at least two corners are clear of the frame edge, unlike a wall or ceiling."""
    return np.count_nonzero(np.any(list(_touching(quad, width, height).values()), axis=0)) <= 2


def find_board_second_look(
    frame: np.ndarray,
    min_area_frac: float = 0.03,
    work_width: int = 640,
    step: float = 12.0,
    aspect: float | None = None,
) -> tuple[np.ndarray | None, float, float]:
    """Search for a board that find_board_edges cannot detect.

    The board can be darker than its background or extend beyond one edge of the frame. A dark
    border around the frame supplies the missing edge. The surface must resemble a board more
    closely to compensate for the weaker evidence.

    shortcut: the frame edge replaces a missing side, so the shape is approximate until the camera
    is turned. The user is asked to turn it.
    """
    h, w = frame.shape[:2]
    pad = round(0.04 * w)
    padded = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    quad, score, rank = find_ranked(
        padded, max(min_area_frac, 0.05), work_width, step, aspect=aspect, pad=pad
    )
    if quad is None:
        return None, 0.0, 0.0
    quad = np.clip(quad - pad, 0, [w - 1, h - 1]).astype(np.float32)
    return (quad, score, rank) if _mostly_inside(quad, w, h) else (None, 0.0, 0.0)
