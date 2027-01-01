"""Camera calibration: lens distortion and the camera matrix K.

`calypso calibrate` collects views of a printed ChArUco sheet, computes K and the distortion with
Zhang's method (cv2.calibrateCamera) and saves them as JSON. `calypso --calibration cam.json` then
corrects every frame, which keeps the board edges straight and supplies the exact K for the aspect
ratio and pose estimates.

```mermaid
flowchart LR
    SHEET["ChArUco sheet<br/>IDs 10-26"] --> VIEWS["15 different views"]
    VIEWS --> ZHANG["calibrateCamera<br/>K, distortion"]
    ZHANG --> JSON["cam.json"]
    JSON --> UND["Undistorter<br/>remap each frame"]
```

The procedure is adapted from OpenCV's calibrate_camera_charuco.cpp sample (Apache-2.0). The DLT
functions verify the OpenCV result and support calibration objects with known 3D geometry.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .geometry import camera_matrix

SQUARES = (7, 5)
FIRST_ID = 10  # Reserve marker IDs 0–3 for the board corners


def charuco_board(square: float = 30.0, marker: float = 22.0) -> cv2.aruco.CharucoBoard:
    """Return the printed target: a chessboard with a marker in every white square."""
    ids = np.arange(FIRST_ID, FIRST_ID + (SQUARES[0] * SQUARES[1]) // 2, dtype=np.int32)
    return cv2.aruco.CharucoBoard(
        SQUARES, square, marker, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), ids
    )


def make_charuco_sheet(dpi: int = 300, square_mm: float = 30.0) -> np.ndarray:
    """Return a printable target. Seven by five squares of 30 mm fit on landscape A4 at 100%."""
    px = int(round(square_mm / 25.4 * dpi))
    board = charuco_board(square_mm, square_mm * 22 / 30)
    img = board.generateImage((SQUARES[0] * px, SQUARES[1] * px), marginSize=0, borderBits=1)
    pad = px // 2
    img = cv2.copyMakeBorder(img, pad, pad + px // 2, pad, pad, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(
        img,
        f"Calypso calibration sheet: {square_mm:g} mm squares, print at 100%",
        (pad, img.shape[0] - px // 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        px / 180,
        0,
        max(1, px // 120),
    )
    return img


@dataclass
class Calibration:
    """Calibration of one lens: the camera matrix K and the distortion coefficients."""

    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]
    rms: float
    views: int

    def save(self, path: str | Path) -> None:
        """Write the calibration to a JSON file."""
        Path(path).write_text(
            json.dumps(
                {
                    "K": self.K.tolist(),
                    "dist": self.dist.ravel().tolist(),
                    "image_size": list(self.image_size),
                    "rms_px": self.rms,
                    "views": self.views,
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        """Read a calibration from a JSON file."""
        d = json.loads(Path(path).read_text())
        return cls(
            np.array(d["K"], np.float64),
            np.array(d["dist"], np.float64),
            tuple(d["image_size"]),
            float(d.get("rms_px", 0.0)),
            int(d.get("views", 0)),
        )

    def scaled_to(self, size: tuple[int, int]) -> Calibration:
        """Return the calibration scaled to another resolution with the same aspect ratio."""
        if tuple(size) == tuple(self.image_size):
            return self
        sx, sy = size[0] / self.image_size[0], size[1] / self.image_size[1]
        if abs(sx - sy) > 0.01:
            raise ValueError(
                f"calibrated at {self.image_size}, camera gives {size}: aspect differs"
            )
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return Calibration(K, self.dist, tuple(size), self.rms, self.views)


class Collector:
    """Selection of ChArUco views with enough corners and a new position."""

    def __init__(self, min_corners: int = 10, min_shift: float = 0.04):
        """Create an empty collection.

        `min_shift` is the required difference between views as a share of the frame width.
        """
        self.board = charuco_board()
        self.detector = cv2.aruco.CharucoDetector(self.board)
        self.min_corners, self.min_shift = min_corners, min_shift
        self.obj: list[np.ndarray] = []
        self.img: list[np.ndarray] = []
        self.image_size: tuple[int, int] | None = None
        self._centres: list[np.ndarray] = []

    def detect(self, frame: np.ndarray):
        """Detect the chessboard corners in a frame."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _, _ = self.detector.detectBoard(gray)
        return corners, ids

    def add(self, frame: np.ndarray) -> bool:
        """Add a frame if it provides a new view. Return whether it was kept."""
        h, w = frame.shape[:2]
        self.image_size = (w, h)
        corners, ids = self.detect(frame)
        if ids is None or len(ids) < self.min_corners:
            return False
        obj, img = self.board.matchImagePoints(corners, ids)
        # Require one sheet corner to move by min_shift times the frame width.
        # A change in position, scale or tilt can satisfy this check.
        H, _ = cv2.findHomography(obj.reshape(-1, 3)[:, :2], img.reshape(-1, 2))
        if H is None:
            return False
        sx, sy = self.board.getChessboardSize()
        s = self.board.getSquareLength()
        outer = np.float32([[0, 0], [sx * s, 0], [sx * s, sy * s], [0, sy * s]]).reshape(-1, 1, 2)
        key = cv2.perspectiveTransform(outer, H).ravel() / w
        if any(np.abs(key - k).max() < self.min_shift for k in self._centres):
            return False
        self._centres.append(key)
        self.obj.append(obj.astype(np.float32))
        self.img.append(img.astype(np.float32))
        return True

    def undo(self):
        """Remove the last accepted view and allow its pose to be captured again."""
        if self.obj:
            self.obj.pop()
            self.img.pop()
            self._centres.pop()

    def calibrate(self) -> Calibration:
        """Compute K and the lens distortion from all views with Zhang's method.

        The true size of the squares and their image positions are known. OpenCV finds the lens
        parameters that explain all views best. `rms` is the remaining error in pixels.
        """
        if len(self.obj) < 4:
            raise ValueError(f"need at least 4 views, have {len(self.obj)}")
        rms, K, dist, _, _ = cv2.calibrateCamera(self.obj, self.img, self.image_size, None, None)
        return Calibration(K, dist, self.image_size, float(rms), len(self.obj))


class BoardLens:
    """Estimation of the focal length from views of the board itself.

    In every view, the sides of the board must meet at right angles and its aspect ratio must be the
    same. Only one focal length satisfies both conditions. The views must differ, so the estimate
    requires movement of the camera or the board.

    shortcut: only the focal length is estimated, a lens with visible distortion needs the sheet
    """

    VIEWS, SHIFT, AGREE = 5, 0.06, 0.10

    def __init__(self, aspect: float | None = None):
        """Create an estimator. `aspect` is the true width-to-height ratio, when it is known."""
        self.aspect = aspect
        self.views: list[np.ndarray] = []
        self.size: tuple[int, int] | None = None
        self.K: np.ndarray | None = None

    def add(self, corners: np.ndarray, size: tuple[int, int]) -> bool:
        """Add the corners of a stationary, fully visible board. Return whether K was estimated."""
        if self.K is not None and size == self.size:
            return False
        if size != self.size:
            self.views, self.K, self.size = [], None, size
        q = np.asarray(corners, np.float64)
        shape = (q - q.mean(axis=0)) / size[
            0
        ]  # Translation alone gives little information about the lens
        if any(np.abs(shape - s).max() < self.SHIFT / 2 for s, _ in self.views):
            return False
        self.views = [*self.views, (shape, q)][-12:]
        if len(self.views) < self.VIEWS:
            return False
        focal = self._solve([v for _, v in self.views])
        if focal is None:
            return False
        # Require consistent calibration when any single view is omitted.
        for i in range(len(self.views)):
            other = self._solve([v for j, (_, v) in enumerate(self.views) if j != i])
            if other is None or abs(np.log(other / focal)) > self.AGREE:
                return False
        self.K = camera_matrix(focal, size)
        return True

    def _solve(self, quads) -> float | None:
        """Test 200 focal lengths and return the one that satisfies both conditions best."""
        w, h = self.size
        unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        sides = []
        for q in quads:
            H = cv2.getPerspectiveTransform(unit, np.float32(q - (w / 2, h / 2))).astype(np.float64)
            sides.append(H[:, :2])
        sides = np.stack(sides)
        focals = w * np.geomspace(0.45, 3.0, 200)
        rays = (
            sides[None] / np.stack([focals, focals, np.ones_like(focals)], axis=1)[:, None, :, None]
        )
        length = np.linalg.norm(rays, axis=2)
        square = (rays[..., 0] * rays[..., 1]).sum(axis=2) / length.prod(axis=2)
        shape = np.log(length[..., 0] / length[..., 1])
        true = np.log(self.aspect) if self.aspect else np.median(shape, axis=1, keepdims=True)
        cost = np.minimum(square**2 + (shape - true) ** 2, 0.05).mean(axis=1)
        best = int(cost.argmin())
        if best in (0, len(focals) - 1) or np.sqrt(cost[best]) > 0.04:
            return None
        return float(focals[best])


class Undistorter:
    """Removal of lens distortion with a precomputed map.

    The output has the same K, so pixel coordinates keep their meaning while straight lines become
    straight.
    """

    def __init__(self, cal: Calibration, size: tuple[int, int]):
        """Compute the source position of every output pixel."""
        self.cal = cal.scaled_to(size)
        self.size = tuple(size)
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.cal.K, self.cal.dist, None, self.cal.K, self.size, cv2.CV_16SC2
        )

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Correct one frame."""
        return cv2.remap(
            frame, self.map1, self.map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )

    def points(self, pts: np.ndarray) -> np.ndarray:
        """Convert points from the original frame to the corrected frame."""
        p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return (
            cv2.undistortPoints(p, self.cal.K, self.cal.dist, P=self.cal.K)
            .reshape(-1, 2)
            .astype(np.float32)
        )


# Calibration from a target with known 3D geometry.
def dlt_projection_matrix(X: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute the 3x4 matrix P with x ~ P X from at least six non-coplanar points.

    A p = 0 with |p| = 1 is solved by SVD. The points are first normalised (Hartley) to keep A well
    conditioned.
    """
    X, x = np.asarray(X, np.float64), np.asarray(x, np.float64)
    if len(X) < 6:
        raise ValueError("DLT needs at least 6 points")

    def norm(p):
        """Centre and scale the points to improve the numerical accuracy of the solution."""
        c = p.mean(0)
        s = np.sqrt(p.shape[1]) / np.mean(np.linalg.norm(p - c, axis=1))
        T = np.eye(p.shape[1] + 1)
        T[:-1, :-1] *= s
        T[:-1, -1] = -s * c
        return T, (T @ np.c_[p, np.ones(len(p))].T).T

    T2, xn = norm(x)
    T3, Xn = norm(X)
    rows = []
    for Xw, (u, v, _) in zip(Xn, xn):
        rows.append(np.r_[Xw, 0, 0, 0, 0, -u * Xw])
        rows.append(np.r_[0, 0, 0, 0, Xw, -v * Xw])
    _, _, Vt = np.linalg.svd(np.array(rows))
    P = np.linalg.inv(T2) @ Vt[-1].reshape(3, 4) @ T3
    return P / np.linalg.norm(P[2, :3])


def decompose_projection(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose P = K [R | t] with an RQ decomposition of the left 3x3 block.

    Return K with K[2, 2] = 1 and positive focal lengths, the rotation R and the translation t.
    """
    M = P[:, :3]
    # Compute RQ via QR of the row-reversed transpose.
    E = np.flipud(np.eye(3))
    Q, U = np.linalg.qr((E @ M).T)
    K = E @ U.T @ E
    R = E @ Q.T
    D = np.diag(np.sign(np.diag(K)))
    K, R = K @ D, D @ R
    t = np.linalg.solve(K, P[:, 3])
    if np.linalg.det(R) < 0:
        R, t = -R, -t
    return K / K[2, 2], R, t
