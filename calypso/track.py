"""Keeping the board steady over time.

Tracker      smooths corner detections, rejects one-off wrong detections (a person's arm
             making a fake quad), holds the last good corners when the board is briefly
             lost, and re-locks when the board really moved.
CameraMonitor  notices a covered camera (black frame) and a bumped camera, by phase
             correlation of the whole frame against a reference. Adapted from
             clemuuuu/Whiteboard_scanner's CameraMonitor (MIT, credited). The board itself
             must confirm a move before the lock changes.
ShapeLock    decides the output size once per lock: from the measured board if known,
             otherwise from the Zhang & He aspect estimate (median over the first frames),
             then keeps it fixed so the board image doesn't change size while you watch.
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

    jump_frac   a detection further than this fraction of the board diagonal from the
                current estimate is an outlier until it repeats `confirm` times.
    alpha_still / alpha_move: smoothing weight for new detections when the board is still
                (removes jitter) and when it is clearly moving (follows quickly).
    hold_frames keep the last corners this long when detection fails.
    """

    ACQUIRE = 3                    # agreeing detections needed for the first lock
    STEADY = 90                    # Consecutive frames required to replace a stale lock (about 3 s)

    def __init__(self, jump_frac: float = 0.04, confirm: int = 5, alpha_still: float = 0.15,
                 alpha_move: float = 0.6, hold_frames: int = 150, fixed_camera: bool = True):
        """Nothing is found yet. `corners` will be the board we believe in."""
        self.fixed_camera = fixed_camera
        self.jump_frac, self.confirm = jump_frac, confirm
        self.alpha_still, self.alpha_move = alpha_still, alpha_move
        self.hold_frames = hold_frames
        self.corners: np.ndarray | None = None
        self.locks = 0             # increments on every new lock (consumers reset on change)
        self._initial = deque(maxlen=9)
        self._pending = deque(maxlen=max(self.ACQUIRE, confirm))
        self._missed = 0
        self._steady: np.ndarray | None = None   # Rejected candidate observed repeatedly
        self._steady_n = 0
        self.last_jitter = 0.0     # Movement of the smoothed corners in frame pixels

    def reset(self) -> None:
        """Forget the board and start again."""
        self.corners = None
        self._initial.clear()
        self._pending.clear()
        self._missed = 0
        self._steady, self._steady_n = None, 0

    def keep(self) -> None:
        """The board is known to stand where it was, though it was not found: do not give it up."""
        self._missed = 0

    def _lock(self, corners):
        """Take these corners as the board from now on."""
        status = "locked" if self.corners is None else "relocked"
        self.reset()
        self.corners = corners.copy()
        self.locks += 1
        return status

    def _initial_consensus(self):
        """A weak outline may jitter or disappear for a few frames. Require
        five observations of the same stationary surface within nine frames."""
        samples = [q for q in self._initial if q is not None][-5:]
        if len(samples) < 5:
            return None
        quads = np.stack(samples)
        median = np.median(quads, axis=0)
        diag = quad_diagonal(median)
        centres = quads.mean(axis=1)
        if (np.linalg.norm(centres - median.mean(axis=0), axis=1).max() > 0.05 * diag
                or np.linalg.norm(quads - median, axis=2).max() > 0.13 * diag
                or not cv2.isContourConvex(median)):
            return None
        return median

    def update(self, detected: np.ndarray | None, trusted: bool = False, *,
               relocated: bool = False, obstructed: bool = False,
               visible_ink: bool = False) -> str:
        """Feed this frame's detection. Returns a status word for the display.

        trusted: the detection is unambiguous (3+ markers), so it may re-lock at once.

        A stationary occluder can last indefinitely. Ignore a clipped side, and
        require consecutive matching observations before switching camera positions.
        The pipeline checks the previous border and writing to distinguish the two.
        """
        self.last_jitter = 0.0
        if self.corners is None and self.fixed_camera:
            self._initial.append(np.array(detected, np.float32) if visible_ink and detected is not None else None)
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
                tolerance = max(12., self.jump_frac * diag) if initial else max(7., 0.015 * diag)
                self._pending.append(detected)
                while len(self._pending) > self.ACQUIRE:
                    self._pending.popleft()
                if len(self._pending) < self.ACQUIRE or any(
                        max_corner_distance(q, detected) > tolerance for q in self._pending):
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
            # A smaller candidate with one intact side is consistent with a stationary presenter.
            # Prevent that candidate from replacing the lock on time alone.
            if self.fixed_camera and _area(detected) < 0.97 * _area(self.corners) and (
                    np.linalg.norm(detected - self.corners, axis=1) < max(4, jump / 3)).sum() >= 2:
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
    """Share of quad `inner`'s area that lies inside quad `outer`."""
    a = _area(inner)
    if a <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(np.float32(inner), np.float32(outer))
    return float(inter) / a


def _area(q: np.ndarray) -> float:
    """Area of a four-sided shape (shoelace formula)."""
    q = np.asarray(q, np.float64)
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


class CameraMonitor:
    """Returns 'ok', 'black' or 'moved' per frame (adapted from clemuuuu, MIT)."""

    def __init__(self, width: int = 320, shift_frac: float = 0.012, n_confirm: int = 4,
                 every: int = 3):
        """shift_frac: a smaller move than this share of the picture width does not count."""
        self.width = width
        self.threshold = shift_frac * width   # pixels of the small image
        self.n_confirm = n_confirm
        self.every = every                    # Interval between motion checks, in frames
        self.ref = None
        self.window = None
        self.shifts: deque = deque(maxlen=n_confirm)
        self.moved = False
        self._n = 0
        self._last = "ok"

    def _small(self, f: np.ndarray) -> np.ndarray:
        """A small grey copy, 320 pixels wide. That is enough to see a move."""
        h, w = f.shape[:2]
        g = f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        return np.float32(shrink(g, (self.width, max(1, int(h * self.width / w)))))

    def reset(self, f: np.ndarray | None = None) -> None:
        """Take this picture as the one to compare with."""
        self.ref = None if f is None else self._small(f)
        self._last = "ok"
        self.window = None if self.ref is None else cv2.createHanningWindow(self.ref.shape[::-1], cv2.CV_32F)
        self.shifts.clear()
        self.moved = False

    def check(self, f: np.ndarray) -> str:
        """Is the camera covered, or did it move? Compares this picture with the reference."""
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
        """The new camera position is the reference from now on."""
        self.reset(f)


class ShapeLock:
    """Output size for the rectified board, fixed for the duration of one lock."""

    def __init__(self, long_side: int = 1600, model: BoardModel | None = None,
                 aspect: float | None = None, samples: int = 15):
        """Decides how wide and how high the flat board picture is."""
        self.long_side = long_side
        self.model = model
        self.fixed_aspect = aspect if aspect else (model.aspect if model else None)
        self.samples = samples
        self._est: list[float] = []
        self._preview = None
        self._lock_id = -1
        self.aspect: float | None = self.fixed_aspect
        self.source = "board size" if self.fixed_aspect else "estimating"
        self.K: np.ndarray | None = None      # calibrated camera matrix, if any

    def update(self, corners: np.ndarray, lock_id: int, image_size) -> tuple[int, int]:
        """Board image size (w, h), both multiples of 8. Later stages shrink by 4 and 8,
        and INTER_AREA is about 35x slower with a fractional factor."""
        w, h = self._size(corners, lock_id, image_size)
        return max(8, 8 * round(w / 8)), max(8, 8 * round(h / 8))

    def _size(self, corners: np.ndarray, lock_id: int, image_size) -> tuple[int, int]:
        """The size before it is rounded to a multiple of 8."""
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
        """A recognised board keeps the same physical proportions after rotation."""
        if not self.fixed_aspect:
            self._lock_id = lock_id
            self.aspect = size[0] / size[1]
            self.source = "estimated"

    @property
    def settled(self) -> bool:
        """Is the shape of the board decided?"""
        return self.aspect is not None


def _apparent_aspect(c: np.ndarray) -> float:
    """Width divided by height as it looks in the picture, without correcting the angle."""
    c = np.asarray(c, np.float64)
    w = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
    h = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
    return float(np.clip(w / max(h, 1e-6), 0.3, 4.0))


def warp_board(frame: np.ndarray, corners: np.ndarray, size: tuple[int, int],
               interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Straighten the board: from the slanted shape in the camera picture to a flat rectangle.

    corners: the four corners in the camera picture, starting top-left, then clockwise.
    size: width and height of the flat picture.

    A homography H is a 3x3 matrix that connects two views of a flat surface. It has 8 unknown
    numbers. Every corner gives 2 equations (one for x, one for y), so 4 corners are exactly enough."""
    w, h = size
    # Map the detected corners to a rectangle in the output image.
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    # Solve for the projective transform in homogeneous coordinates.
    H = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
    # Sample the input at each output pixel using bilinear interpolation.
    # Inverse mapping avoids the gaps that forward mapping can leave.
    return cv2.warpPerspective(frame, H, (w, h), flags=interpolation,
                               borderMode=cv2.BORDER_REPLICATE)
