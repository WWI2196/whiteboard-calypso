"""Tracking of the board over time.

Tracker        smooths detected corners, rejects isolated wrong detections, keeps the last
               corners when the board is briefly lost and accepts a confirmed move.
CameraMonitor  detects a covered camera and a moved camera from the phase correlation of the
               frame with a reference. Adapted from the CameraMonitor class of
               clemuuuu/Whiteboard_scanner (MIT). The board must confirm a move.
ShapeLock      selects the output size once per lock, from the measured board or from the
               median of the first aspect ratio estimates.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .geometry import (
    BoardModel,
    camera_matrix,
    estimate_aspect,
    max_corner_distance,
    output_size,
    quad_diagonal,
    shrink,
    uncertain_lens,
)


class Tracker:
    """Corner smoothing with outlier rejection.

    jump_frac    a detection further than this share of the board diagonal from the current corners
                 is an outlier until it repeats `confirm` times
    alpha_still  weight of a new detection while the board is stationary, which removes jitter
    alpha_move   weight of a new detection while the board moves, which follows the movement
    hold_frames  number of frames to keep the last corners when detection fails
    """

    ACQUIRE = 3  # Consistent detections needed for the first lock
    STEADY = 90  # Consecutive frames required to replace a stale lock (about 3 s)

    def __init__(
        self,
        jump_frac: float = 0.04,
        confirm: int = 5,
        alpha_still: float = 0.15,
        alpha_move: float = 0.6,
        hold_frames: int = 150,
        fixed_camera: bool = True,
    ):
        """Create a tracker without a board. `corners` holds the accepted outline."""
        self.fixed_camera = fixed_camera
        self.jump_frac, self.confirm = jump_frac, confirm
        self.alpha_still, self.alpha_move = alpha_still, alpha_move
        self.hold_frames = hold_frames
        self.corners: np.ndarray | None = None
        self.locks = 0  # Consumers reset when the lock counter changes
        self._initial = deque(maxlen=9)
        self._pending = deque(maxlen=max(self.ACQUIRE, confirm))
        self._missed = 0
        self._steady: np.ndarray | None = None  # Rejected candidate observed repeatedly
        self._steady_n = 0
        self.last_jitter = 0.0  # Movement of the smoothed corners in frame pixels

    def reset(self) -> None:
        """Discard the current board."""
        self.corners = None
        self._initial.clear()
        self._pending.clear()
        self._missed = 0
        self._steady, self._steady_n = None, 0

    def keep(self) -> None:
        """Extend the hold after the board was confirmed in place without a detection."""
        self._missed = 0

    def _lock(self, corners):
        """Accept the corners as the current board."""
        status = "locked" if self.corners is None else "relocked"
        self.reset()
        self.corners = corners.copy()
        self.locks += 1
        return status

    def _initial_consensus(self):
        """Return the agreed corners of a weak first detection, or None.

        A weak outline can jitter or disappear for a few frames. Five observations of the same
        stationary surface are required within nine frames.
        """
        samples = [q for q in self._initial if q is not None][-5:]
        if len(samples) < 5:
            return None
        quads = np.stack(samples)
        median = np.median(quads, axis=0)
        diag = quad_diagonal(median)
        centres = quads.mean(axis=1)
        if (
            np.linalg.norm(centres - median.mean(axis=0), axis=1).max() > 0.05 * diag
            or np.linalg.norm(quads - median, axis=2).max() > 0.13 * diag
            or not cv2.isContourConvex(median)
        ):
            return None
        return median

    def update(
        self,
        detected: np.ndarray | None,
        trusted: bool = False,
        *,
        relocated: bool = False,
        obstructed: bool = False,
        visible_ink: bool = False,
    ) -> str:
        """Process the detection of one frame and return the tracking status.

        `trusted` marks an unambiguous detection (three or more markers), which can replace the lock
        immediately.

        A stationary person can cover the board indefinitely. A clipped side is therefore ignored,
        and consecutive matching observations are required before a move is accepted. The pipeline
        compares the previous border and writing to distinguish the two cases.
        """
        self.last_jitter = 0.0
        if self.corners is None and self.fixed_camera:
            self._initial.append(
                np.array(detected, np.float32) if visible_ink and detected is not None else None
            )
        # Retain the last corners for the hold period when detection fails.
        if detected is None:
            self._pending.clear()
            self._steady, self._steady_n = None, 0
            self._missed += 1
            if self.corners is not None and self._missed > self.hold_frames:
                self.corners = None
            return "lost" if self.corners is None else "holding"
        detected = np.asarray(detected, np.float32)
        self._missed = 0
        initial = self.corners is None
        # Use the median of three consistent detections to acquire or reacquire a board.
        if initial or relocated:
            if not trusted:
                diag = quad_diagonal(detected)
                tolerance = max(12.0, self.jump_frac * diag) if initial else max(7.0, 0.015 * diag)
                self._pending.append(detected)
                while len(self._pending) > self.ACQUIRE:
                    self._pending.popleft()
                if len(self._pending) < self.ACQUIRE or any(
                    max_corner_distance(q, detected) > tolerance for q in self._pending
                ):
                    if initial and self.fixed_camera and visible_ink:
                        consensus = self._initial_consensus()
                        if consensus is not None:
                            return self._lock(consensus)
                    return "lost" if initial else "outlier"
                detected = np.median(np.stack(self._pending), axis=0).astype(np.float32)
            return self._lock(detected)
        if obstructed:
            self._pending.clear()
            self._steady, self._steady_n = None, 0
            return "occluded"
        # Compare the candidate with the current corners to screen out implausible jumps.
        dist = max_corner_distance(detected, self.corners)
        jump = max(12.0, self.jump_frac * quad_diagonal(self.corners))
        if dist > jump or (self.fixed_camera and dist > 3.0 and not trusted):
            if trusted:
                return self._lock(detected)
            # A smaller candidate with one intact side is consistent with a stationary person.
            # Prevent that candidate from replacing the lock on time alone.
            if (
                self.fixed_camera
                and _area(detected) < 0.97 * _area(self.corners)
                and (np.linalg.norm(detected - self.corners, axis=1) < max(4, jump / 3)).sum() >= 2
            ):
                self._pending.clear()
                self._steady, self._steady_n = None, 0
                return "occluded"
            # Require repeated detections at the new position before accepting a move.
            tol = max(6.0, 0.01 * quad_diagonal(detected))
            if self._steady is not None and max_corner_distance(detected, self._steady) < tol:
                self._steady_n += 1
            else:
                self._steady, self._steady_n = detected, 1
            if self._steady_n >= self.STEADY:
                return self._lock(detected)
            self._pending.append(detected)
            if len(self._pending) >= self.confirm:
                spread = max(max_corner_distance(p, self._pending[-1]) for p in self._pending)
                agreed = np.median(np.stack(self._pending), axis=0).astype(np.float32)
                self._pending.clear()
                ratio = _area(detected) / max(_area(self.corners), 1e-6)
                grows = ratio > 1.03 and spread < tol and _covered(self.corners, detected) > 0.9
                # A small, consistent offset at the same scale refines the current board.
                refine = dist <= jump and abs(ratio - 1) < 0.03
                if spread < jump and refine and self.fixed_camera:
                    # Preserve the saved board and its shape during refinement.
                    self.corners = agreed
                    return "tracking"
                if spread < jump and (grows or refine or not self.fixed_camera):
                    return self._lock(agreed)
                return "occluded"
            return "outlier" if dist > jump else "tracking"
        self._pending.clear()
        self._steady, self._steady_n = None, 0
        # Weight new corners by 0.15 for a stationary board to suppress jitter.
        # Increase the weight to 0.6 while the board is moving.
        a = self.alpha_move if dist > 3.0 else self.alpha_still
        new = (1 - a) * self.corners + a * detected
        self.last_jitter = max_corner_distance(new, self.corners)
        self.corners = new.astype(np.float32)
        return "tracking"


def _covered(inner: np.ndarray, outer: np.ndarray) -> float:
    """Return the share of the area of `inner` that lies inside `outer`."""
    a = _area(inner)
    if a <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(np.float32(inner), np.float32(outer))
    return float(inter) / a


def _area(q: np.ndarray) -> float:
    """Return the area of a quadrilateral with the shoelace formula."""
    q = np.asarray(q, np.float64)
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


class CameraMonitor:
    """Classification of every frame as "ok", "black" or "moved". Adapted from clemuuuu (MIT)."""

    def __init__(
        self, width: int = 320, shift_frac: float = 0.012, n_confirm: int = 4, every: int = 3
    ):
        """Create a monitor. `shift_frac` is the smallest relevant shift as a share of the width."""
        self.width = width
        self.threshold = shift_frac * width  # Motion threshold in downsampled pixels
        self.n_confirm = n_confirm
        self.every = every  # Interval between motion checks, in frames
        self.ref = None
        self.window = None
        self.shifts: deque = deque(maxlen=n_confirm)
        self.moved = False
        self._n = 0
        self._last = "ok"

    def _small(self, f: np.ndarray) -> np.ndarray:
        """Return a grey copy that is 320 pixels wide."""
        h, w = f.shape[:2]
        g = f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        return np.float32(shrink(g, (self.width, max(1, int(h * self.width / w)))))

    def reset(self, f: np.ndarray | None = None) -> None:
        """Use this frame as the new reference."""
        self.ref = None if f is None else self._small(f)
        self._last = "ok"
        self.window = (
            None if self.ref is None else cv2.createHanningWindow(self.ref.shape[::-1], cv2.CV_32F)
        )
        self.shifts.clear()
        self.moved = False

    def check(self, f: np.ndarray) -> str:
        """Compare a frame with the reference and return the camera status."""
        self._n += 1
        if self._n % self.every:
            return self._last
        g = self._small(f)
        if g.mean() < 15:
            self._last = "black"
            return self._last
        if self.ref is None or self.ref.shape != g.shape:
            self.shifts.clear()
            self.moved = False
            self.ref = g
            self.window = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
            self._last = "ok"
            return self._last
        # Estimate global image translation with phase correlation.
        (dx, dy), _ = cv2.phaseCorrelate(self.ref.copy(), g, self.window)
        self.shifts.append((dx, dy))
        if len(self.shifts) == self.n_confirm:
            m = np.array(self.shifts)
            norms = np.hypot(m[:, 0], m[:, 1])
            # Require a consistent shift across multiple samples to reject low-light noise.
            spread = np.hypot(*(m - np.median(m, axis=0)).T).max()
            if (norms > self.threshold).all() and spread < self.threshold / 2:
                self.moved = True
            elif (norms <= self.threshold).all():
                self.moved = False
        self._last = "moved" if self.moved else "ok"
        return self._last

    def accept_current(self, f: np.ndarray) -> None:
        """Accept the current camera position as the new reference."""
        self.reset(f)


class ShapeLock:
    """Output size of the rectified board, fixed for the duration of a lock."""

    def __init__(
        self,
        long_side: int = 1600,
        model: BoardModel | None = None,
        aspect: float | None = None,
        samples: int = 15,
    ):
        """Create a lock for a measured board, a fixed aspect ratio or an estimated one."""
        self.long_side = long_side
        self.model = model
        self.fixed_aspect = aspect if aspect else (model.aspect if model else None)
        self.samples = samples
        self._est: list[float] = []
        self._preview = None
        self._lock_id = -1
        self.aspect: float | None = self.fixed_aspect
        self.source = "board size" if self.fixed_aspect else "estimating"
        self.K: np.ndarray | None = None  # Camera matrix from lens calibration, when present

    def update(self, corners: np.ndarray, lock_id: int, image_size) -> tuple[int, int]:
        """Return the board size (w, h) with both values rounded to a multiple of 8.

        Later stages reduce the board by factors of 4 and 8, and INTER_AREA is about 35 times slower
        with a fractional factor.
        """
        w, h = self._size(corners, lock_id, image_size)
        return max(8, 8 * round(w / 8)), max(8, 8 * round(h / 8))

    def _size(self, corners: np.ndarray, lock_id: int, image_size) -> tuple[int, int]:
        """Return the board size before rounding."""
        if lock_id != self._lock_id:
            self._lock_id = lock_id
            self._est.clear()
            self._preview = None
            if not self.fixed_aspect:
                self.aspect, self.source = None, "estimating"
        if self.fixed_aspect:
            return output_size(self.fixed_aspect, self.long_side)
        if self.aspect is None:
            # Estimate aspect ratio from the four corners using Zhang and He.
            a, focal = estimate_aspect(corners, image_size, K=self.K)
            # For a distant uncalibrated board a few pixels can move a
            # vanishing point enough to reverse portrait and landscape.
            # Regularise only an uncertain lens. Preserve measured dimensions,
            # calibration and well-constrained side views.
            if self.K is None and uncertain_lens(corners, image_size, focal):
                width = image_size[0]
                typical = camera_matrix(width / (2 * np.tan(np.radians(35))), image_size)
                projected, _ = estimate_aspect(corners, image_size, K=typical)
                apparent = _apparent_aspect(corners)
                a = np.sqrt(apparent * projected) if projected else apparent
            if a is not None:
                self._est.append(a)
            # Hold output dimensions while the lens estimate settles so the preview
            # and foreground model share the same coordinate system.
            if self._preview is None:
                self._preview = a if a is not None else _apparent_aspect(corners)
            if len(self._est) < self.samples:
                return output_size(self._preview, self.long_side)
            # Lock the aspect ratio to the median of 15 estimates.
            median = float(np.median(self._est))
            self.aspect = median if abs(median / self._preview - 1) > 0.02 else self._preview
            self.source = "estimated"
        return output_size(self.aspect, self.long_side)

    def retain(self, size, lock_id):
        """Keep the proportions of a recognised board after a rotation."""
        if not self.fixed_aspect:
            self._lock_id = lock_id
            self.aspect = size[0] / size[1]
            self.source = "estimated"

    @property
    def settled(self) -> bool:
        """Return whether the aspect ratio has been fixed."""
        return self.aspect is not None


def _apparent_aspect(c: np.ndarray) -> float:
    """Return the width-to-height ratio of the outline without perspective correction."""
    c = np.asarray(c, np.float64)
    w = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
    h = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
    return float(np.clip(w / max(h, 1e-6), 0.3, 4.0))


def warp_board(
    frame: np.ndarray,
    corners: np.ndarray,
    size: tuple[int, int],
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Rectify the board: map the quadrilateral in the camera frame to a rectangle.

    `corners` start at the top left and continue clockwise. `size` is the width and height of the
    output.

    A homography is a 3x3 matrix that relates two views of a plane. It has eight degrees of freedom.
    Each corner provides two equations, so four corners determine it exactly.
    """
    w, h = size
    # Map the detected corners to a rectangle in the output image.
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    # Solve for the projective transform in homogeneous coordinates.
    H = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
    # Sample the input at each output pixel using bilinear interpolation.
    # Inverse mapping avoids the gaps that forward mapping can leave.
    return cv2.warpPerspective(
        frame, H, (w, h), flags=interpolation, borderMode=cv2.BORDER_REPLICATE
    )
