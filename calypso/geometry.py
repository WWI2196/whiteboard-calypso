"""Board geometry: corner order, physical dimensions and aspect ratio.

The aspect ratio estimate follows Zhang and He, "Whiteboard scanning and image enhancement", Digital
Signal Processing 17(2), 2007, Section 2. The four image corners of a rectangle determine the focal
length of the camera and the width-to-height ratio of the rectangle, given square pixels and a
principal point at the image centre. This preserves the proportions of the writing when the size of
the board is unknown.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def shrink(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Reduce an image to `size` (w, h) with area interpolation at a predictable speed.

    INTER_AREA is about 35 times slower with a fractional factor. The image is therefore first
    resized to the nearest whole multiple of the target size.
    """
    h, w = img.shape[:2]
    if w > size[0] and h > size[1]:
        whole = tuple(n * max(2, round(a / n)) for a, n in zip((w, h), size))
        if whole != (w, h):
            img = cv2.resize(img, whole, interpolation=cv2.INTER_LINEAR)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return corners as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    # At steep angles, coordinate-sum and coordinate-difference extrema can coincide.
    # Follow the convex perimeter clockwise, starting at the top-left corner.
    offset = pts - pts.mean(axis=0)
    ring = pts[np.argsort(np.arctan2(offset[:, 1], offset[:, 0]))]
    return np.roll(ring, -int(np.argmin(ring.sum(axis=1))), axis=0)


def line_through(p, q) -> np.ndarray:
    """Homogeneous line through two points."""
    return np.cross([p[0], p[1], 1.0], [q[0], q[1], 1.0])


def max_corner_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Return the largest distance between corresponding corners in pixels."""
    return float(
        np.max(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64), axis=1))
    )


def quad_diagonal(q: np.ndarray) -> float:
    """Return the length of the longer diagonal in pixels."""
    q = np.asarray(q, np.float64)
    return float(max(np.linalg.norm(q[2] - q[0]), np.linalg.norm(q[3] - q[1])))


@dataclass
class BoardModel:
    """Physical layout of a board with ArUco markers, in any unit of length.

    Markers 0 to 3 are at the TL, TR, BR and BL corners. Each is `marker` wide and lies `margin`
    inside both board edges. With these measurements, two visible markers locate the board and its
    aspect ratio is known.
    """

    width: float = 120.0
    height: float = 90.0
    marker: float = 6.0
    margin: float = 2.0

    def marker_corners(self, i: int) -> np.ndarray:
        """Return the board coordinates of a marker's corners in ArUco order (TL, TR, BR, BL)."""
        m, s, W, H = self.margin, self.marker, self.width, self.height
        x0, y0 = [(m, m), (W - m - s, m), (W - m - s, H - m - s), (m, H - m - s)][i]
        return np.float32([[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]])

    @property
    def board_corners(self) -> np.ndarray:
        """Return the corners of the physical board in its own unit."""
        return np.float32([[0, 0], [self.width, 0], [self.width, self.height], [0, self.height]])

    @property
    def aspect(self) -> float:
        """Return the width divided by the height."""
        return self.width / self.height

    @classmethod
    def parse(cls, size: str, marker: float = 6.0, margin: float = 2.0) -> BoardModel:
        """Create a model from text: "120x90" gives BoardModel(120, 90, marker, margin)."""
        w, h = map(float, size.lower().replace(" ", "").split("x"))
        return cls(w, h, marker, margin)


def estimate_aspect(
    corners: np.ndarray,
    image_size: tuple[int, int],
    default_fov_deg: float = 70.0,
    K: np.ndarray | None = None,
) -> tuple[float | None, float | None]:
    """Estimate the width-to-height ratio of a rectangle and the focal length in pixels.

    The method of Zhang and He (2007) is applied to `corners` in TL, TR, BR, BL order. Return
    (aspect, focal). `focal` is None when it cannot be recovered, as in a nearly frontal view. A
    typical webcam field of view is then assumed, which has little effect because a frontal view is
    barely distorted. `aspect` is None when the corners are inconsistent with a rectangle. A
    calibrated `K` supplies the focal length and the principal point.
    """
    w_img, h_img = image_size
    u0, v0 = w_img / 2.0, h_img / 2.0
    c = np.asarray(corners, np.float64)
    # Opposite edges of a rectangle meet at vanishing points in the image.
    # Use the vanishing points to estimate focal length and aspect ratio.
    m1, m2, m4, m3 = [np.array([p[0], p[1], 1.0]) for p in c]  # TL, TR, BR, BL
    den2 = np.dot(np.cross(m2, m4), m3)
    den3 = np.dot(np.cross(m3, m4), m2)
    if abs(den2) < 1e-9 or abs(den3) < 1e-9:
        return None, None
    k2 = np.dot(np.cross(m1, m4), m3) / den2
    k3 = np.dot(np.cross(m1, m4), m2) / den3
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1
    focal = None
    if K is not None:
        A_inv = np.linalg.inv(K)
        a2, a3 = A_inv @ n2, A_inv @ n3
        ratio2 = float(a2 @ a2) / max(float(a3 @ a3), 1e-12)
        aspect = float(np.sqrt(ratio2)) if np.isfinite(ratio2) and ratio2 > 0 else None
        return (aspect if aspect and 0.2 < aspect < 5.0 else None), float(K[0, 0])
    if abs(n2[2]) > 1e-6 and abs(n3[2]) > 1e-6:
        f2 = -(1.0 / (n2[2] * n3[2])) * (
            (n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 * u0)
            + (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 * v0)
        )
        # Limit the estimated field of view to approximately 10–150 degrees.
        if f2 > 0:
            f = float(np.sqrt(f2))
            if 0.3 * w_img < f < 6.0 * w_img:
                focal = f
    f = focal if focal is not None else (w_img / 2.0) / np.tan(np.radians(default_fov_deg / 2.0))
    A_inv = np.linalg.inv(np.array([[f, 0, u0], [0, f, v0], [0, 0, 1.0]]))
    a2, a3 = A_inv @ n2, A_inv @ n3
    # Rectangular board axes must be perpendicular in camera coordinates.
    # Allow more uncertainty when focal length is unknown and reject nearly parallel axes.
    if focal is None and abs(a2 @ a3) > 0.8 * np.linalg.norm(a2) * np.linalg.norm(a3):
        return None, None
    ratio2 = float(a2 @ a2) / max(float(a3 @ a3), 1e-12)
    if not np.isfinite(ratio2) or ratio2 <= 0:
        return None, focal
    aspect = float(np.sqrt(ratio2))
    if not 0.2 < aspect < 5.0:
        return None, focal
    return aspect, focal


def output_size(aspect: float, long_side: int) -> tuple[int, int]:
    """Return the pixel size (w, h) of the rectified board for an aspect ratio."""
    if aspect >= 1:
        return int(long_side), max(1, int(round(long_side / aspect)))
    return max(1, int(round(long_side * aspect))), int(long_side)


@dataclass
class Pose:
    """Position of the camera relative to the board."""

    angle_deg: float  # Angle between the board normal and the ray to its centre
    distance_cm: float | None  # Distance when the board size is known
    focal: float  # px
    source: str  # Focal length source (calibrated, estimated or assumed)


def camera_matrix(focal: float, image_size: tuple[int, int]) -> np.ndarray:
    """Return the camera matrix K, which maps a direction to a pixel.

    `focal` is in pixels. The principal point is the image centre (w / 2, h / 2).
    """
    w, h = image_size
    return np.array([[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1.0]])


def uncertain_lens(corners, image_size, focal):
    """Return whether an outline is too small to support an extreme focal length estimate.

    Both the share of the image and the number of pixels are checked. Cropping an image to the board
    increases the share without adding information.
    """
    width, height = image_size
    area = cv2.contourArea(np.float32(corners))
    return area < max(320 * 240, 0.04 * width * height) and (
        focal is None or not 0.48 * width < focal < 1.1 * width
    )


def board_pose(
    corners: np.ndarray,
    image_size: tuple[int, int],
    K: np.ndarray | None = None,
    board_size: tuple[float, float] | None = None,
    default_fov_deg: float = 70.0,
) -> Pose | None:
    """Estimate the viewing angle, and the distance when the size of the board is known.

    The board is the plane Z = 0, so its homography is H = K [r1 r2 t] up to scale. K comes from the
    calibration, the focal length estimate or an assumed 70 degree lens. The focal length cannot be
    estimated in a frontal view, but the viewing angle is then small in any case.
    """
    aspect, focal = estimate_aspect(corners, image_size, default_fov_deg, K)
    if K is not None:
        source = "calibrated"
    elif focal is not None and not uncertain_lens(corners, image_size, focal):
        K, source = camera_matrix(focal, image_size), "estimated"
    else:
        f = (image_size[0] / 2.0) / np.tan(np.radians(default_fov_deg / 2.0))
        K, source = camera_matrix(f, image_size), "assumed"
        if focal is not None:
            aspect, _ = estimate_aspect(corners, image_size, K=K)
    if board_size is not None:
        bw, bh = board_size
    elif aspect is not None:
        bw, bh = aspect, 1.0
    else:
        return None
    obj = np.float32([[0, 0], [bw, 0], [bw, bh], [0, bh]])
    # The board-to-image homography factors as H = K [r1 r2 t].
    H = cv2.getPerspectiveTransform(obj, np.asarray(corners, np.float32)).astype(np.float64)
    # Remove camera intrinsics to recover the board's rotation axes and translation.
    B = np.linalg.inv(K) @ H
    lam = 2.0 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
    if B[2, 2] * lam < 0:  # Choose the sign that places the board in front of the camera
        lam = -lam
    r1, r2, t = lam * B[:, 0], lam * B[:, 1], lam * B[:, 2]
    # The cross product gives the board normal.
    n = np.cross(r1, r2)
    centre = t + r1 * bw / 2 + r2 * bh / 2
    # Measure the angle between the normal and the camera ray to the board centre.
    cos = abs(float(n @ centre)) / max(np.linalg.norm(n) * np.linalg.norm(centre), 1e-12)
    angle = float(np.degrees(np.arccos(np.clip(cos, 0.0, 1.0))))
    dist = float(np.linalg.norm(centre)) if board_size is not None else None
    return Pose(angle, dist, float(K[0, 0]), source)
