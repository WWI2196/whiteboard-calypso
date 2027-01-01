"""Finding the board: markers when they are visible, edges when they are not.

`BoardFinder(method="auto")` tries the ArUco markers first (most reliable) and falls back
to the marker-free edge finder, frame by frame, reporting which one it used. In far mode it
also searches for much smaller boards and markers, and looks closely (cropped, enlarged)
around where the board was last seen.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..geometry import BoardModel
from .aruco import MarkerFinder, board_from_markers, make_marker_sheet
from .edges import (
    cut_side,
    find_board_edges,
    find_board_second_look,
    find_ranked,
    plain_surface,
)

__all__ = [
    "BoardFinder",
    "Detection",
    "MarkerFinder",
    "board_from_markers",
    "cut_side",
    "find_board_edges",
    "make_marker_sheet",
    "plain_surface",
]

METHODS = ("auto", "aruco", "edges")
WEAK_RANK = 0.55   # Observed surface scores: at least 0.6 for 99% of boards, 0.52 for a curtain, 0.23 for a cupboard


@dataclass
class Detection:
    """One answer of the search: where the board is, and how sure we are."""
    corners: np.ndarray        # Float32 (4, 2), TL, TR, BR, BL in frame pixels
    method: str                # "aruco" or "edges"
    markers: int = 0           # IDs of detected ArUco markers
    score: float = 0.0         # Edges use side support × fill. ArUco uses marker count / 4.
    fit_error: float = 0.0     # aruco + model: homography reprojection error in px
    weak: bool = False         # Weak candidates require an even surface before locking
    second_look: bool = False  # Second-pass edge detections also require visible writing


def _roi_around(corners: np.ndarray, shape, grow: float = 0.3) -> tuple[int, int, int, int]:
    """The part of the picture around the last known board, a little larger on every side."""
    h, w = shape[:2]
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0)
    gx, gy = (x1 - x0) * grow + 16, (y1 - y0) * grow + 16
    return (int(max(0, x0 - gx)), int(max(0, y0 - gy)),
            int(min(w, x1 + gx)), int(min(h, y1 + gy)))


class BoardFinder:
    """Looks for the board in one picture. Markers first if they are allowed, edges otherwise."""

    def __init__(self, method: str = "auto", model: BoardModel | None = None,
                 far: bool = False, min_area_frac: float = 0.03, work_width: int = 640,
                 edge_step: float = 12.0, min_markers: int = 2):
        """method: auto, aruco or edges. model: the measured size of the board, if we know it."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.method = method
        self.model = model
        self._aspect = model.aspect if model is not None else None
        self.min_markers = min_markers
        self.edge_step = edge_step
        self._min_area, self._work_width = min_area_frac, work_width
        self.set_far(far)
        self._no_marker_frames = 0
        self._second = False       # The second-pass edge search found the previous candidate
        self.unsure = False        # Search the full frame until the current board lock is confirmed

    def set_far(self, far: bool) -> None:
        """Far mode: the camera is at the back of the room, so also accept a very small board."""
        self.far = far
        self.markers = MarkerFinder(far=far)
        # Far: accept boards down to 0.5% of the frame, and look at a finer resolution.
        self.min_area_frac = 0.005 if far else self._min_area
        self.work_width = max(self._work_width, 1280) if far else self._work_width

    def find(self, frame: np.ndarray, prior: np.ndarray | None = None) -> Detection | None:
        """Find the board in this picture. Returns None if there is none.

        prior: where the board was before, so the search can look there first."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.method in ("auto", "aruco"):
            # On an unmarked board, amortise ArUco detection across ten frames
            # once edge tracking is established.
            if self.method == "aruco" or self._no_marker_frames < 30 or self._no_marker_frames % 10 == 0:
                det = self._find_markers(gray, prior)
                if det is not None:
                    self._no_marker_frames = 0
                    return det
            self._no_marker_frames += 1
            if self.method == "aruco":
                return None
        return self._find_edges(frame, prior)

    def _find_markers(self, gray, prior) -> Detection | None:
        """Search with the printed ArUco markers in the corners of the board."""
        need = 4 if self.model is None else self.min_markers
        found = self.markers.detect(gray)
        if len(found) < 4 and self.far and prior is not None:
            # Upscale the previous board region to recover markers missed at full resolution.
            # Detection becomes unreliable when a marker is about 12 px wide.
            close = self.markers.detect(gray, roi=_roi_around(prior, gray.shape), upscale=2.0)
            for k, v in close.items():
                found.setdefault(k, v)
        corners, err = board_from_markers(found, self.model, self.min_markers)
        if corners is None:
            return None
        return Detection(corners, "aruco", markers=len(found), score=len(found) / 4.0,
                         fit_error=err)

    def _find_edges(self, frame, prior) -> Detection | None:
        """Search without markers, by the edges of the board (edges.py).

        If the first search finds nothing good, a second one also allows a board that is darker than
        the wall or that runs out of the picture."""
        if self.far and prior is not None:
            x0, y0, x1, y1 = _roi_around(prior, frame.shape)
            crop = frame[y0:y1, x0:x1]
            if crop.shape[0] > 32 and crop.shape[1] > 32:
                q, s = find_board_edges(crop, min_area_frac=0.15,
                                        work_width=min(crop.shape[1], 960), step=self.edge_step,
                                        aspect=self._aspect)
                if q is not None:
                    return Detection(q + np.float32([x0, y0]), "edges", score=s)
        args = (self.min_area_frac, self.work_width, self.edge_step)
        q, s, second = None, 0.0, False
        searching = prior is None or self.unsure
        if self._second and searching:      # Try the last successful detector first
            q, s, _ = find_board_second_look(frame, *args, aspect=self._aspect)
            second = q is not None
        if q is None:
            tried, self._second = self._second and searching, False
            q, s, rank = find_ranked(frame, *args, aspect=self._aspect)
            if (rank < WEAK_RANK and searching and not tried
                    and (q is None or (s < 0.9 and frame.ndim == 3 and not plain_surface(frame, q)))):
                q2, s2, _ = find_board_second_look(frame, *args, aspect=self._aspect)
                if q2 is not None:
                    q, s, second = q2, s2, True
            weak = rank < WEAK_RANK or second
        else:
            weak = True
        self._second = second or (self._second and not searching)
        if q is None:
            return None
        return Detection(q, "edges", score=s, weak=weak, second_look=second)
