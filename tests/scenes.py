"""Rendered whiteboard scenes with exact reference data, for tests and benchmarks.

A board image with text in three marker colours and optional ArUco markers is projected into the
frame of a pinhole camera. Uneven light, glare and sensor noise are added, and people can cover part
of the board. The corners and the ink pixels are therefore known exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from calypso.geometry import BoardModel
from calypso.settings import load

BOARD_W, BOARD_H = 1200, 900  # board image pixels (= 120 x 90 cm at 10 px/cm)
MARKER, MARGIN = 100, 20  # marker size and margin in board pixels
MODEL = BoardModel(BOARD_W, BOARD_H, MARKER, MARGIN)
TEXT = ["CO4204 B3 test", "x^2 + y^2 = r^2", "homography H = K[R|t]"]
COLOURS = [(20, 20, 20), (200, 40, 40), (30, 120, 30)]  # BGR: black, blue, green


def board_image(markers: bool = True, text_scale: float = 2.2, thickness: int = 5) -> np.ndarray:
    """Return the flat board with text and optional markers."""
    b = np.full((BOARD_H, BOARD_W, 3), 245, np.uint8)
    for i, t in enumerate(TEXT):
        cv2.putText(
            b,
            t,
            (160, 280 + 200 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            COLOURS[i],
            thickness,
            cv2.LINE_AA,
        )
    if markers:
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        s, q = MARKER, MARGIN
        for i, (x, y) in enumerate(
            [(q, q), (BOARD_W - q - s, q), (BOARD_W - q - s, BOARD_H - q - s), (q, BOARD_H - q - s)]
        ):
            b[y : y + s, x : x + s] = cv2.cvtColor(
                cv2.aruco.generateImageMarker(d, i, s), cv2.COLOR_GRAY2BGR
            )
    return b


def ink_mask(markers: bool = False) -> np.ndarray:
    """Return the ink pixels of the board image, without the markers."""
    return cv2.cvtColor(board_image(markers), cv2.COLOR_BGR2GRAY) < 200


def camera_corners(
    yaw_deg: float,
    pitch_deg: float = 8.0,
    distance_cm: float = 300.0,
    shift=(0.0, 0.0),
    f: float = 1400.0,
    size=(1920, 1080),
    board_cm=(120.0, 90.0),
) -> np.ndarray:
    """Return the image corners (TL, TR, BR, BL) of a board seen by a pinhole camera."""
    W, H = board_cm
    obj = np.array([[-W / 2, -H / 2, 0], [W / 2, -H / 2, 0], [W / 2, H / 2, 0], [-W / 2, H / 2, 0]])
    R, _ = cv2.Rodrigues(np.array([np.radians(pitch_deg), np.radians(yaw_deg), 0.0]))
    pc = (R @ obj.T).T + np.array([shift[0], shift[1], distance_cm])
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
    uv = (K @ pc.T).T
    return (uv[:, :2] / uv[:, 2:]).astype(np.float32)


@dataclass
class Scene:
    """A rendered frame and its reference data."""

    frame: np.ndarray
    corners: np.ndarray  # true board corners in the frame
    H: np.ndarray  # board image -> frame homography
    person_mask: np.ndarray = field(default=None)  # frame pixels covered by people
    ideal: np.ndarray = field(default=None)  # corners without lens distortion


def lens_matrix(f: float = 1400.0, size=(1920, 1080)) -> np.ndarray:
    """Return the camera matrix of a lens with the given field of view."""
    return np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])


def distort_points(pts, K, dist) -> np.ndarray:
    """Return the positions of ideal points after distortion by the lens."""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    xn = (p - K[:2, 2]) / np.array([K[0, 0], K[1, 1]])
    out, _ = cv2.projectPoints(
        np.c_[xn, np.ones(len(xn))], np.zeros(3), np.zeros(3), K, np.asarray(dist, np.float64)
    )
    return out.reshape(-1, 2).astype(np.float32)


_LENS_MAPS: dict = {}


def distort_frame(frame: np.ndarray, K, dist) -> np.ndarray:
    """Return the image that a distorting lens would record of the ideal image."""
    h, w = frame.shape[:2]
    key = (h, w, tuple(np.round(K.ravel(), 3)), tuple(np.round(np.ravel(dist), 6)))
    if key not in _LENS_MAPS:
        grid = np.mgrid[0:h, 0:w][::-1].reshape(2, -1).T.astype(np.float64).reshape(-1, 1, 2)
        und = (
            cv2.undistortPoints(grid, K, np.asarray(dist, np.float64), P=K)
            .reshape(h, w, 2)
            .astype(np.float32)
        )
        _LENS_MAPS[key] = (und[..., 0].copy(), und[..., 1].copy())
    mx, my = _LENS_MAPS[key]
    return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def draw_clutter(img: np.ndarray, items: list, seed: int = 0) -> None:
    """Draw room objects that resemble a board: (kind, (x, y, w, h)) in frame pixels.

    The kinds are door (tall, brown and framed), poster (detailed picture with a white margin),
    window (bright panes with bars), frame (dark picture frame) and shelf (horizontal edges).
    """
    rng = np.random.default_rng(seed + 1000)
    for kind, (x, y, w, h) in items:
        x, y, w, h = int(x), int(y), int(w), int(h)
        if kind == "door":
            cv2.rectangle(img, (x - 8, y - 8), (x + w + 8, y + h), (40, 55, 75), -1)
            cv2.rectangle(img, (x, y), (x + w, y + h), (70, 105, 150), -1)
            cv2.circle(img, (x + int(0.85 * w), y + h // 2), max(3, w // 25), (190, 190, 200), -1)
        elif kind == "poster":
            cv2.rectangle(img, (x, y), (x + w, y + h), (235, 235, 235), -1)
            m = max(4, w // 14)
            pic = rng.integers(0, 255, (max(2, h // 12), max(2, w // 12), 3), dtype=np.uint8)
            pic = cv2.resize(pic, (w - 2 * m, h - 3 * m), interpolation=cv2.INTER_CUBIC)
            img[y + m : y + h - 2 * m, x + m : x + w - m] = pic
            cv2.putText(
                img,
                "SEMINAR",
                (x + m, y + h - m // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.4, w / 300),
                (30, 30, 160),
                2,
            )
        elif kind == "window":
            cv2.rectangle(img, (x - 6, y - 6), (x + w + 6, y + h + 6), (200, 200, 200), -1)
            cv2.rectangle(img, (x, y), (x + w, y + h), (250, 245, 235), -1)
            cv2.line(img, (x + w // 2, y), (x + w // 2, y + h), (150, 150, 150), max(3, w // 40))
            cv2.line(img, (x, y + h // 2), (x + w, y + h // 2), (150, 150, 150), max(3, w // 40))
        elif kind == "frame":
            cv2.rectangle(img, (x, y), (x + w, y + h), (30, 30, 30), -1)
            cv2.rectangle(
                img,
                (x + w // 10, y + h // 10),
                (x + w - w // 10, y + h - h // 10),
                (150, 170, 160),
                -1,
            )
        elif kind == "shelf":
            for k in range(4):
                yy = y + k * h // 3
                cv2.rectangle(img, (x, yy), (x + w, yy + max(4, h // 20)), (60, 80, 110), -1)
        else:
            raise ValueError(kind)


def render(
    corners,
    wall: int = 90,
    markers: bool = True,
    people: list | None = None,
    seed: int = 0,
    glare: bool = True,
    light: bool = True,
    noise: float = 4.0,
    size=(1920, 1080),
    blur: float = 0.0,
    board: np.ndarray | None = None,
    clutter: list | None = None,
    exposure: float = 1.0,
    motion_blur: float = 0.0,
    lens: tuple | None = None,
) -> Scene:
    """Render a board in a room and return the scene.

    people       list of (cx, cy, rx, ry) ellipses for bodies with a head above, in frame px
    clutter      objects behind the board, see draw_clutter
    exposure     brightness factor below 1 for a dim room, applied before the noise
    motion_blur  length of a horizontal camera shake in pixels
    lens         (K, dist) of a distorting lens; `corners` are then the distorted positions
                 and `ideal` contains the pinhole positions
    """
    fw, fh = size
    b = board_image(markers) if board is None else board
    src = np.float32([[0, 0], [BOARD_W, 0], [BOARD_W, BOARD_H], [0, BOARD_H]])
    Hm = cv2.getPerspectiveTransform(src, np.float32(corners))
    sc = np.full((fh, fw, 3), wall, np.uint8)
    if clutter:
        draw_clutter(sc, clutter, seed)
    cv2.warpPerspective(
        b, Hm, (fw, fh), dst=sc, borderMode=cv2.BORDER_TRANSPARENT, flags=cv2.INTER_AREA
    )
    pm = np.zeros((fh, fw), np.uint8)
    for cx, cy, rx, ry in people or []:
        cv2.ellipse(sc, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, (60, 50, 45), -1)
        cv2.circle(sc, (int(cx), int(cy - ry - 0.25 * ry)), int(0.5 * rx), (120, 140, 170), -1)
        cv2.ellipse(pm, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, 255, -1)
        cv2.circle(pm, (int(cx), int(cy - ry - 0.25 * ry)), int(0.5 * rx), 255, -1)
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    out = sc.astype(np.float32)
    if light:
        out *= (0.55 + 0.45 * xx / fw)[..., None]
    if glare:
        out += (60 * np.exp(-(((xx - 0.62 * fw) ** 2 + (yy - 0.37 * fh) ** 2) / (2 * 90**2))))[
            ..., None
        ]
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    if motion_blur > 0:
        k = np.zeros((1, int(motion_blur) | 1), np.float32)
        k[:] = 1.0 / k.size
        out = cv2.filter2D(out, -1, k)
    if lens is not None:
        out = distort_frame(out, *lens)
    out *= exposure
    if noise > 0:
        out += np.random.default_rng(seed).normal(0, noise, out.shape).astype(np.float32)
    frame = np.clip(out, 0, 255).astype(np.uint8)
    true = cv2.perspectiveTransform(src.reshape(-1, 1, 2), Hm).reshape(4, 2)
    if lens is not None:
        pm = distort_frame(pm, *lens)
        return Scene(frame, distort_points(true, *lens), Hm, pm, ideal=true)
    return Scene(frame, true, Hm, pm, ideal=true)


def corner_error(det, truth) -> float:
    """Return the largest distance between detected and true corners."""
    if det is None:
        return float("inf")
    return float(np.max(np.linalg.norm(np.float32(det) - np.float32(truth), axis=1)))


# Named scenes used by tests and benchmarks (corners from the starter's stress test).
QUAD_30 = [[520, 180], [1500, 300], [1480, 860], [540, 960]]
QUAD_55 = [[700, 120], [1350, 330], [1340, 820], [710, 1000]]
PERSON_CORNER = [(640, 900, 170, 330)]  # covers the bottom-left corner
TWO_PEOPLE = [(640, 900, 170, 330), (1500, 420, 150, 300)]


CLUTTER_KINDS = ["door", "poster", "window", "frame", "shelf"]


def busy_room(seed: int, size=(1920, 1080)):
    """Return a random room: (board corners, objects, wall brightness).

    The board is seen at 0 to 55 degrees with two to four similar objects beside it.
    """
    r = np.random.default_rng(seed)
    fw, fh = size
    ang, bw = r.uniform(0, 55), r.uniform(380, 800) * fw / 1920
    cx, cy = r.uniform(0.36, 0.62) * fw, r.uniform(0.4, 0.57) * fh
    hw, hh = bw / 2 * np.cos(np.radians(ang)), bw * r.uniform(0.5, 0.75) / 2
    t = r.uniform(0, 0.2) * hh
    quad = [
        [cx - hw, cy - hh + t],
        [cx + hw, cy - hh - t],
        [cx + hw, cy + hh + t],
        [cx - hw, cy + hh - t],
    ]
    x0, x1 = cx - hw - 40, cx + hw + 40
    items = []
    for _ in range(r.integers(2, 5)):
        k = CLUTTER_KINDS[r.integers(0, len(CLUTTER_KINDS))]
        w = r.uniform(120, 360) * fw / 1920
        h = w * r.uniform(1.2, 3.2) if k == "door" else w * r.uniform(0.6, 1.4)
        left = r.random() < 0.5 and x0 - w > 10
        x = r.uniform(10, x0 - w) if left else r.uniform(min(x1, fw - 20 - w), fw - 20 - w)
        y = r.uniform(20, max(21, fh - 20 - h))
        if x + w < fw - 10 and y > 0:
            items.append((k, (x, y, w, h)))
    return quad, items, int(r.choice([60, 90, 140, 200]))


def load_strong(*args, **kwargs):
    """Load settings with the `scan` look, for tests that evaluate its strokes."""
    settings = load(*args, **kwargs)
    settings.clean.preset = "scan"
    return settings
