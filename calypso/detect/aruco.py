"""Board detection with printed ArUco markers.

Markers 0 to 3 of DICT_4X4_50 are placed near the TL, TR, BR and BL corners of the board. They are
printed with `calypso markers`. With a BoardModel, the homography from board to image is fitted to
the corners of every visible marker, so the board is found when a person covers one or two markers.
The use of four corner markers follows PicoPlanetDev/whiteboard-recorder. The fit to any subset of
the markers was developed for this project.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..geometry import BoardModel

DICTIONARY = cv2.aruco.DICT_4X4_50


class MarkerFinder:
    """Detector for markers 0 to 3. Far mode accepts much smaller markers."""

    def __init__(self, far: bool = False):
        """Configure the OpenCV detector with subpixel corner refinement."""
        self.far = far
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        if far:
            # Default is 3% of the image size per side, which rejects markers under ~15 px
            # on a 1080p frame. Smaller markers decode fine down to about 12 px.
            params.minMarkerPerimeterRate = 0.01
        self._det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY), params)

    def detect(
        self, gray: np.ndarray, roi: tuple[int, int, int, int] | None = None, upscale: float = 1.0
    ) -> dict[int, np.ndarray]:
        """Return the corners of every detected marker in frame pixels, by marker ID.

        `roi` (x0, y0, x1, y1) and `upscale` allow far mode to search an enlarged region.
        """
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


def board_from_markers(
    found: dict[int, np.ndarray], model: BoardModel | None = None, min_markers: int = 2
) -> tuple[np.ndarray | None, float]:
    """Return the board corners and the fit error in pixels, or (None, inf).

    Without a model, all four markers are required and the outer corner of each is returned. With a
    model, a homography from board units to the image is fitted to all visible marker corners, with
    RANSAC for three or more markers. The corners of the physical board are then projected.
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
    """Return a portrait A4 page with the four labelled corner markers.

    Print it at 100% and attach each marker at its corner of the board.
    """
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
        page[y0 : y0 + s, x0 : x0 + s] = cv2.aruco.generateImageMarker(d, i, s)
        cv2.putText(
            page,
            labels.get(i, str(i)),
            (x0, y0 + s + int(8 * px_per_mm)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9 * dpi / 150,
            0,
            2,
        )
    cv2.putText(
        page,
        f"Calypso corner markers, DICT_4X4_50, {marker_mm:g} mm. Print at 100%.",
        (int(10 * px_per_mm), int(12 * px_per_mm)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6 * dpi / 150,
        0,
        2,
    )
    return page
