"""Image quality indicators for the operator. They are measurements, not a legibility score."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import shrink


@dataclass(frozen=True)
class BoardQuality:
    """Quality of the camera's view of the board, shown in the details panel."""

    width: int
    height: int
    light: int
    glare: float
    edge: float | None
    angle: float | None

    @property
    def focus(self):
        """Rate the sharpness of the pen strokes from the steepness of their edges."""
        if self.edge is None:
            return "No clear strokes"
        return "Soft" if self.edge < 0.23 else "Defined"

    @property
    def hint(self):
        """Return the most useful advice for the current view."""
        if self.glare > 0.025:
            return "Reduce the reflection or change the light angle"
        if self.light >= 252:
            return "Check exposure for washed-out strokes"
        if self.light < 115:
            return "Add even light across the board"
        if self.angle is not None and self.angle > 60:
            return "Aim more squarely at the board"
        if self.focus == "Soft":
            return "Steady the camera and check focus"
        if self.limited:
            return "Fine pen detail limited at this resolution"
        if self.edge is None:
            return "Focus needs visible writing"
        return "Board in view"

    @property
    def limited(self):
        """Return whether the board covers too few camera pixels for fine writing."""
        return min(self.width, self.height) < 320

    def summary(self):
        """Return the measurements as one line for the camera window."""
        return (
            f"{self.width}x{self.height} px    Focus  {self.focus}    "
            f"Light  {self.light}/255    Glare  {self.glare:.1%}"
        )

    def public(self):
        """Return the measurements as a dictionary for the web page."""
        return dict(
            width=self.width,
            height=self.height,
            focus=self.focus,
            light=self.light,
            glare=round(self.glare, 4),
            angle=self.angle,
            limited=self.limited,
            hint=self.hint,
        )


def measure(board, corners, angle=None):
    """Measure resolution, focus, light and glare of the visible board.

    Resolution comes from the shorter of each pair of opposite sides, in camera pixels. Focus is
    left unrated when there is too little ink or only low-level noise.
    """
    sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    width, height = round(float(min(sides[1::2]))), round(float(min(sides[::2])))
    h, w = board.shape[:2]
    # Evaluate focus at or below the camera's resolution. Warping can enlarge
    # the image without adding detail.
    scale = min(1.0, width / w, height / h, 640 / max(h, w))
    size = (max(16, round(w * scale)), max(16, round(h * scale)))
    raw = shrink(board, size)
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)[2:-2, 2:-2].astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.65)
    light = int(np.median(gray[::3, ::3]))
    glare = float(np.mean(gray >= max(245, light + 18)))
    local = cv2.dilate(gray, np.ones((13, 13), np.uint8)) - cv2.erode(
        gray, np.ones((13, 13), np.uint8)
    )
    strong = local > max(25, 0.28 * light)
    edge = None
    if np.count_nonzero(strong) > 80:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=0.125)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=0.125)
        gradient = cv2.magnitude(gx, gy)
        edge = float(np.percentile(gradient[strong] / local[strong], 96))
    return BoardQuality(
        width, height, light, glare, edge, round(float(angle)) if angle is not None else None
    )
