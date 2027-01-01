"""Board finder from printed ArUco markers ("aruco").

Markers from DICT_4X4_50 with IDs 0..3 sit near the TL, TR, BR, BL board corners (print them
with `calypso markers`). With a BoardModel (the measured board and marker positions) the
board-to-image homography is fitted to EVERY visible marker corner, so the board is still
found when a person covers one or two markers. The 4-marker idea comes from
PicoPlanetDev/whiteboard-recorder (credited); fitting to any subset is ours.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..geometry import BoardModel

DICTIONARY = cv2.aruco.DICT_4X4_50


class MarkerFinder:
    """Detects markers 0..3. `far=True` accepts much smaller markers (far camera mode)."""

    def __init__(self, far: bool = False):
        """Set up the OpenCV marker detector, with exact (subpixel) corners."""
        self.far = far
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        if far:
            # Default is 3% of the image size per side, which rejects markers under ~15 px
            # on a 1080p frame. Smaller markers decode fine down to about 12 px.
            params.minMarkerPerimeterRate = 0.01
        self._det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY), params)

    def detect(self, gray: np.ndarray, roi: tuple[int, int, int, int] | None = None,
               upscale: float = 1.0) -> dict[int, np.ndarray]:
        """Marker id -> 4x2 corners in frame pixels. `roi` (x0, y0, x1, y1) and `upscale`
        let far mode look closely at the area where the board was last seen."""
        x0 = y0 = 0
        img = gray
        if roi is not None:
            x0, y0, x1, y1 = roi
            img = gray[y0:y1, x0:x1]
        if upscale != 1.0:
            img = cv2.resize(img, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
        corners, ids, _ = self._det.detectMarkers(img)
        if ids is None:
            return {}
        out = {}
        for i, c in zip(ids.ravel(), corners):
            if 0 <= int(i) <= 3:
                out[int(i)] = c.reshape(4, 2) / upscale + np.float32([x0, y0])
        return out


def board_from_markers(found: dict[int, np.ndarray], model: BoardModel | None = None,
                       min_markers: int = 2) -> tuple[np.ndarray | None, float]:
    """(corners TL,TR,BR,BL, fit error in px) from detected markers, or (None, inf).

    model=None: needs all 4 markers; returns each marker's outer corner.
    model given: homography from board units to image fitted to all visible marker corners
    (RANSAC with 3+ markers), then the real board corners are projected.
    """
    if model is None:
        if len(found) < 4:
            return None, float("inf")
        return np.array([found[k][k] for k in range(4)], dtype=np.float32), 0.0
    if len(found) < min_markers:
        return None, float("inf")
    ids = sorted(found)
    src = np.concatenate([model.marker_corners(i) for i in ids])
    dst = np.concatenate([found[i] for i in ids]).astype(np.float32)
    if len(ids) >= 3:
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    else:
        H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        return None, float("inf")
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.sqrt(np.mean(np.sum((proj - dst) ** 2, axis=1))))
    corners = cv2.perspectiveTransform(model.board_corners.reshape(-1, 1, 2), H).reshape(4, 2)
    return corners.astype(np.float32), err


def make_marker_sheet(marker_mm: float = 60.0, dpi: int = 300, ids=(0, 1, 2, 3)) -> np.ndarray:
    """An A4 page (portrait) with the four corner markers and their labels, ready to print
    at 100% scale. Cut them out and stick each at its board corner."""
    px_per_mm = dpi / 25.4
    W, H = int(210 * px_per_mm), int(297 * px_per_mm)
    page = np.full((H, W), 255, np.uint8)
    s = int(round(marker_mm * px_per_mm))
    d = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    labels = {0: "0: top-left", 1: "1: top-right", 2: "2: bottom-right", 3: "3: bottom-left"}
    cols, rows = 2, 2
    for k, i in enumerate(ids):
        cx = int((k % cols + 0.5) * W / cols)
        cy = int((k // cols + 0.5) * H / rows)
        x0, y0 = cx - s // 2, cy - s // 2
        if s > min(W / cols, H / rows) - 40:
            raise ValueError("markers too big for 4 per A4 page; the largest is about 100 mm")
        page[y0:y0 + s, x0:x0 + s] = cv2.aruco.generateImageMarker(d, i, s)
        cv2.putText(page, labels.get(i, str(i)), (x0, y0 + s + int(8 * px_per_mm)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9 * dpi / 150, 0, 2)
    cv2.putText(page, f"Calypso corner markers, DICT_4X4_50, {marker_mm:g} mm. Print at 100%.",
                (int(10 * px_per_mm), int(12 * px_per_mm)), cv2.FONT_HERSHEY_SIMPLEX,
                0.6 * dpi / 150, 0, 2)
    return page
