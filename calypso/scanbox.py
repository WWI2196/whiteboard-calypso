"""Scanner-style board box on the camera window, and moving its corners by hand.

While Calypso searches, a guide box shows where to aim. When the board is found, the box
glides from where it was onto the board's corners (like phone document-scanner apps) and the
board is tinted. Any corner can then be dragged with the mouse; the pipeline uses those
corners until `a` (back to automatic) or `r` (reset).

Corner grabbing (nearest corner within a radius; press, drag, release) is adapted from the
PolygonInteractor of andrewdcampbell/OpenCV-Document-Scanner, rewritten for OpenCV windows.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def guide_box(image_size: tuple[int, int], aspect: float = 4 / 3, fill: float = 0.7) -> np.ndarray:
    """A centred rectangle (TL, TR, BR, BL) of the given width/height ratio, covering `fill`
    of the frame in its tighter direction. Shown while no board is found."""
    w, h = image_size
    bh = min(fill * h, fill * w / aspect)
    bw = bh * aspect
    x0, y0 = (w - bw) / 2, (h - bh) / 2
    return np.float32([[x0, y0], [x0 + bw, y0], [x0 + bw, y0 + bh], [x0, y0 + bh]])


class ScanBox:
    """The box drawn on the camera window: eases towards the board's corners, or back to the
    guide box when the board is lost. Purely visual; the pipeline never uses it."""

    def __init__(self, glide_s: float = 0.12):
        """glide_s: how fast the box moves to the board."""
        self.glide_s = glide_s          # Animation time constant. Near completion after about three time constants.
        self.shown: np.ndarray | None = None

    def update(self, target: np.ndarray | None, image_size, dt: float, aspect: float = 4 / 3,
               snap: bool = False) -> np.ndarray:
        """Move the box a part of the way to the corners. dt: seconds since the last picture."""
        goal = guide_box(image_size, aspect) if target is None else np.float32(target)
        if self.shown is None:
            self.shown = guide_box(image_size, aspect)   # Animate the guide into the first detected outline
        if snap:
            self.shown = goal.copy()
        else:
            k = 1.0 - math.exp(-max(dt, 0.0) / self.glide_s)
            self.shown = self.shown + k * (goal - self.shown)
        return self.shown.copy()


class CornerEditor:
    """Mouse dragging of one corner at a time, in frame pixels. Keeps its own copy of the
    quad while dragging, so the corner being moved keeps its index even if it crosses another."""

    def __init__(self):
        """No corner is held."""
        self.active: int | None = None
        self.quad: np.ndarray | None = None

    def press(self, pt, corners: np.ndarray | None, radius: float) -> bool:
        """Mouse down: take the nearest corner, if it is close enough."""
        if corners is None:
            return False
        d = np.hypot(*(np.float32(corners) - np.float32(pt)).T)
        i = int(np.argmin(d))
        if d[i] > radius:
            return False
        self.active, self.quad = i, np.float32(corners).copy()
        return True

    def drag(self, pt) -> np.ndarray | None:
        """Mouse moved: move the corner we hold."""
        if self.active is None:
            return None
        self.quad[self.active] = pt
        return self.quad.copy()

    def release(self) -> None:
        """Mouse up: let the corner go."""
        self.active, self.quad = None, None


def _dashed(img, a, b, colour, thick, dash):
    """Draw a dashed line."""
    a, b = np.float32(a), np.float32(b)
    n = max(1, int(np.hypot(*(b - a)) // (2 * dash)))
    for i in range(n):
        p = a + (b - a) * (2 * i) / (2 * n)
        q = a + (b - a) * (2 * i + 1) / (2 * n)
        cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), colour, thick, cv2.LINE_AA)


def draw_box(img: np.ndarray, quad: np.ndarray, colour, found: bool, scale: float = 1.0,
             active: int | None = None) -> None:
    """Draw the box in place. Found: tinted board, solid border, round corner handles.
    Searching: dashed guide box with corner brackets."""
    q = np.float32(quad)
    pts = q.astype(np.int32)
    t = max(1, int(round(2 * scale)))
    if not found:
        for i in range(4):
            _dashed(img, q[i], q[(i + 1) % 4], (255, 255, 255), t, 14 * scale)
            for j in (i - 1, i + 1):                       # L-shaped bracket at each corner
                end = q[i] + 0.12 * (q[j % 4] - q[i])
                cv2.line(img, tuple(pts[i]), tuple(int(v) for v in end), (255, 255, 255), 3 * t, cv2.LINE_AA)
        return
    x, y, w, h = cv2.boundingRect(pts)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if x1 > x0 and y1 > y0:                                # Restrict tinting to the outline's bounding rectangle
        roi = img[y0:y1, x0:x1]
        tint = roi.copy()
        # Keep the camera preview untinted so the pen colour remains accurate.
        cv2.fillPoly(tint, [pts - (x0, y0)], (255, 255, 255), cv2.LINE_AA)
        cv2.addWeighted(tint, 0.045, roi, 0.955, 0, dst=roi)
    cv2.polylines(img, [pts], True, colour, 2 * t, cv2.LINE_AA)
    for i, p in enumerate(pts):
        r = int((16 if i == active else 11) * scale)
        cv2.circle(img, tuple(p), r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(p), r, colour, t + 1, cv2.LINE_AA)
