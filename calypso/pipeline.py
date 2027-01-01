"""Processing of one camera frame into a clean board without the person.

```mermaid
flowchart LR
    F["Frame"] --> M["Camera check<br/>covered or moved"]
    M --> D["Find board<br/>markers or edges"]
    D --> T["Track<br/>smooth, reject outliers"]
    T --> S["Board shape<br/>measured or estimated"]
    S --> W["Rectify<br/>homography"]
    W --> C["Clean"]
    C --> O["Keep covered writing<br/>StableBoard"]
    O --> G["Translucent person"]
    O --> H["Board history<br/>pre-erase snapshots"]
```

`Pipeline.process(frame)` returns a `FrameResult` with the intermediate images, the status and the
duration of every stage in milliseconds.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibrate import BoardLens
from .detect import BoardFinder, Detection, cut_side, plain_surface
from .enhance import (
    Cleaner,
    CleanParams,
    FrameStack,
    SensorStack,
    StrokeHistory,
    deblur,
    native_size,
    room_light,
    scan_grid,
    soften,
)
from .geometry import (
    Pose,
    board_pose,
    max_corner_distance,
    order_corners,
    quad_diagonal,
    shrink,
)
from .history import History
from .native import BACKEND, kernels
from .occlusion import StableBoard, ghost_overlay, person_overlay
from .person import board_in_shadow
from .quality import BoardQuality, measure
from .registration import BoardReference, PushedBoard, writing_shift
from .settings import Settings
from .track import CameraMonitor, ShapeLock, Tracker, warp_board

# These states keep the previous corners until a new pose can be confirmed.
HELD = ("holding", "outlier", "occluded")
GHOST = 0.5  # Person overlay opacity
CUT_TURN = {"left": "left", "right": "right", "top": "up", "bottom": "down"}


@dataclass
class FrameResult:
    """Result of one camera frame, used by the windows, the web viewer and the log."""

    # lost | locked | tracking | holding | outlier | occluded | relocked | manual
    status: str = "lost"
    camera: str = "ok"  # ok | black | moved
    detection: Detection | None = None
    corners: np.ndarray | None = None  # Smoothed corners used for the warp
    method: str = "-"  # aruco | edges | manual | - (held)
    board_raw: np.ndarray | None = None  # Rectified board before cleaning
    board_clean: np.ndarray | None = None
    board_view: np.ndarray | None = None  # Displayed board with optional person outline
    person: np.ndarray | None = None  # Person mask at board resolution
    size: tuple[int, int] | None = None
    aspect_source: str = ""
    timings: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    px_per_cm: float | None = None  # Source camera pixels per board centimetre
    quality: BoardQuality | None = None
    notice: str | None = None  # One-time user notification
    saved: str | None = None  # Type of history snapshot taken on this frame
    pose: Pose | None = None  # Viewing angle and distance
    frame: np.ndarray | None = None  # Undistorted camera frame when calibrated


@dataclass
class Cleaned:
    """One cleaned sample of the board and the camera frame it was made from."""

    raw: np.ndarray
    corners: np.ndarray
    started: float  # Monotonic time when cleaning started
    seconds: float
    segment_ms: float
    person: np.ndarray | None
    objects: np.ndarray | None  # Objects in the foreground besides the person
    shadow: np.ndarray | None = None  # Person shadow on the rectified board
    move: np.ndarray | None = None  # 3×3 transform applied to the saved board
    scan: np.ndarray | None = None  # Scan-grid image before stroke filtering
    board: np.ndarray | None = None  # Cleaned image at board resolution


@dataclass
class Outline:
    """Position of the person in one camera frame."""

    board: np.ndarray  # Person mask at board resolution
    tiles: np.ndarray  # Camera tiles covered by the person
    started: float
    seconds: float
    person: np.ndarray | None = None  # Camera-space mask at one-eighth resolution
    matte: np.ndarray | None = None  # Soft person mask at output board resolution
    raw: np.ndarray | None = None  # Rectified frame associated with the mask
    shadow: np.ndarray | None = None  # Shadow mask excluded from the person mask


class Pipeline:
    """Complete processing from the camera frame to the clean board.

    The pipeline finds and tracks the board, rectifies and cleans it, and keeps the writing behind a
    person.
    """

    # About two seconds of consistent corrections before moving the saved board.
    LASTING = 16

    def __init__(self, settings: Settings):
        """Create all processing stages for the given settings."""
        self.s = settings
        self.model = settings.board.model()
        self.K = None  # Camera matrix from calibration, when available
        self.calibration = None
        self.undistort = None
        if settings.camera.calibration:
            from .calibrate import Calibration

            self.calibration = Calibration.load(settings.camera.calibration)
        self.lens = BoardLens(self.model.aspect if self.model else None)
        d, t, o = settings.detect, settings.track, settings.occlusion
        self.finder = BoardFinder(
            d.method, self.model, d.far, d.min_area_frac, d.work_width, d.edge_step, d.min_markers
        )
        self.tracker = Tracker(
            t.jump_frac, t.confirm, t.alpha_still, t.alpha_move, t.hold_frames, t.fixed_camera
        )
        self.monitor = CameraMonitor() if t.monitor else None
        self.shape = ShapeLock(settings.output.long_side, self.model, settings.board.aspect)
        self.cleaner = Cleaner(
            settings.clean.preset,
            CleanParams(
                sat_weight=settings.clean.sat_weight, glare_ratio=settings.clean.glare_ratio
            ),
        )
        self.stable = StableBoard(o.still_seconds, o.object_seconds)
        self._sample_dt = self.stable.sample_dt
        self.stack = FrameStack(settings.clean.stack_frames)
        self.strokes = StrokeHistory()
        self.sharp = SensorStack(8, tol=1.0, rolling=True)
        self.segmenter = None
        self._person = None
        self._obstructed = False
        self._worker = self._job = self._job_key = None

        # Run foreground segmentation independently so it can update more often than cleaning.
        self._mask_worker = self._mask_job = None
        self._mask_lock = threading.Lock()
        self._mask: Outline | None = None
        self._soft_mask = self._ink = self._off = None
        self._view = SameView()
        self._pushed = PushedBoard()
        self._held = ("lost", "-")  # Status and detector from the previous search
        self._changed = 0.0  # Time of last image change
        if o.segmenter:
            from .person import PersonSegmenter  # optional extra (MediaPipe)

            self.segmenter = PersonSegmenter()
            # Use segmentation to distinguish the person from new writing. Smaller update
            # cells let strokes beside the hand appear sooner.
            self.stable = StableBoard(
                min(o.still_seconds, 0.4), o.object_seconds, grid=(128, 80), motion_fraction=0.05
            )
        hs = settings.history
        self.history = (
            History(hs.every_seconds, erase_fraction=hs.erase_fraction, max_items=hs.max_items)
            if hs.enabled
            else None
        )
        self.reference = BoardReference()
        self._unprotected_view = None
        self._last_pose = None
        self._still = StillPicture()
        self._better = deque(maxlen=10)  # Candidate outline observed without a person in front
        self._finds = deque(maxlen=60)  # Candidate outlines collected before the lock is confirmed
        self._voted = False
        self._paper = None  # Smoothed colour estimate of the bare board
        self._proven = False  # The current lock was confirmed with a clear view of the board
        self._searches = 0
        self._lock_id = -1
        self._det: Detection | None = None  # Last search result
        self._steady = False  # Previous frame tracked with no pending change
        self.backend = BACKEND
        self.manual: np.ndarray | None = None  # Manual corners override detection
        self._manual_n = 0

    def _lasting(self, shift, size, alone) -> bool:
        """Return whether the outline has had the same offset for about two seconds.

        A person who passes by can displace the outline briefly. Without this check, the whole board
        would move and return.
        """
        old, self._off = self._off, None
        if shift is None:
            return False
        matrix, far, sure = shift
        if not (far > 4 if alone else sure and far > 0.012 * size[0]):
            return False
        w, h = size
        at = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), matrix)
        seen = old[1] + 1 if old is not None and np.abs(at - old[0]).max() < 0.006 * w else 1
        self._off = at, seen
        if seen < self.LASTING:
            return False
        self._off = None
        return True

    def _steady_ink(self, board, person=None) -> np.ndarray:
        """Average small differences between samples, which otherwise make strokes appear to move.

        A real change is much larger and is applied immediately.
        """
        old, kept = self._ink, self.stable.board
        if old is not None and old[0] == self._lock_id and old[1].shape == board.shape:
            b, g, r = cv2.split(cv2.absdiff(board, old[1]))
            change = cv2.blur(np.float32(cv2.max(cv2.max(b, g), r)), (7, 7))
            new = np.clip((change - 12) / 20, 0.12, 1)
            board = cv2.blendLinear(board, old[1], new, 1 - new)
        memory = board
        if person is not None and person.any() and kept is not None and kept.shape == board.shape:
            # Keep the board pixels behind the person to prevent grey outlines after they move.
            near = cv2.dilate(np.uint8(person), np.ones((25, 25), np.uint8)) > 0
            memory = board.copy()
            memory[near] = kept[near]
        self._ink = self._lock_id, memory
        return board

    def _outline(self, frame, corners, size) -> Outline:
        """Return the person in this frame as a mask at board size. This method is thread-safe."""
        with self._mask_lock:
            t = time.monotonic()
            mask = self._steady_outline(self.segmenter.board_mask(frame, corners, size), t)
            tiles = self._view.tiles(self.segmenter.last)
            # Associate segmentation with the camera frame that produced it.
            matte = raw = shadow = None
            if self.cleaner.preset != "dark" and mask.any():
                matte = self.segmenter.board_matte(frame.shape[1::-1], corners, size)
                raw = warp_board(frame, corners, size)
                kept = self.stable.board
                if kept is not None and kept.shape == raw.shape:
                    shadow = board_in_shadow(mask, raw, kept)
            if shadow is not None:
                mask[shadow] = False
                matte[shadow] = 0
            self._mask = Outline(
                mask,
                tiles,
                t,
                time.monotonic() - t,
                self.segmenter.last[4::8, 4::8],
                matte,
                raw,
                shadow,
            )
            return self._mask

    def _steady_outline(self, mask, now) -> np.ndarray:
        """Fill small holes in the mask and bridge a single missed detection.

        A white shirt can resemble the board and leave holes.
        """
        small = cv2.resize(
            np.uint8(mask) * 255,
            (mask.shape[1] // 4, mask.shape[0] // 4),
            interpolation=cv2.INTER_AREA,
        )
        solid = np.uint8(small > 127)
        shapes, _ = cv2.findContours(1 - solid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        holes = [c for c in shapes if cv2.contourArea(c) < 0.01 * solid.size]
        cv2.drawContours(solid, holes, -1, 1, -1)
        value = np.float32(solid)
        old = self._soft_mask
        if old is not None and old[0].shape == value.shape and now - old[1] < 0.3:
            value = np.maximum(
                value, 0.6 * old[0]
            )  # Retain the previous outline through a single missed frame
        self._soft_mask = value, now
        value = cv2.GaussianBlur(value, (0, 0), 2)
        return cv2.resize(value, mask.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 0.5

    def _follow_person(self, frame, corners, size) -> None:
        """Update the person outline between board samples, so that the overlay moves smoothly.

        At most half of the time of one processor core is used. A slow computer receives fewer
        updates.
        """
        m = self._mask
        if (self._mask_job is not None and not self._mask_job.done()) or self._mask_lock.locked():
            return
        if m is not None and time.monotonic() - m.started < 2 * m.seconds:
            return
        if self._mask_job is not None:
            job, self._mask_job = self._mask_job, None  # Report each failed job once
            job.result()
        if self._mask_worker is None:
            self._mask_worker = ThreadPoolExecutor(1, "outline")
        self._mask_job = self._mask_worker.submit(self._outline, frame, corners.copy(), size)

    def _clean(
        self, frame, raw, stacked, mean, origin, corners, size, native, angle, occl
    ) -> Cleaned:
        """Clean one board sample. In live operation this runs on a worker thread, one sample at a
        time.
        """
        started, t = time.monotonic(), time.perf_counter()
        # Detect the person before ink enhancement to keep foreground out of the stroke mask.
        person = shadow = None
        if self.segmenter is not None and occl:
            outline = self._outline(frame, corners, size)
            person, shadow = outline.board, outline.shadow
        segment = time.perf_counter() - t
        if person is None or not person.any():
            self.cleaner.quality = measure(raw, corners, angle)
        self.cleaner.objects = None
        scan = board = None
        if native and self.cleaner.preset == "scan":
            # Rectify the floating-point mean once at sensor scale.
            # An 8-bit round trip can discard a weak line entirely.
            small = warp_board(mean, corners - origin, native, cv2.INTER_CUBIC)
            # Keep fractional stroke positions through the temporal filter.
            scan = self.cleaner.scan_small(
                small,
                native,
                exclude=person,
                output_size=scan_grid(native, size),
                samples=len(self.sharp.frames),
            )
        else:
            if native and self.cleaner.preset == "natural":
                small = warp_board(mean, corners - origin, native, cv2.INTER_CUBIC)
                board = self.cleaner.natural(small, size, person, self.stable.board)
            else:
                if native:
                    stacked = deblur(warp_board(mean, corners - origin, size), native)
                board = self.cleaner(stacked, exclude=person, kept=self.stable.board)
        # Register new samples to the saved writing so that updates combine strokes at the same
        # coordinates.
        objects, move = self.cleaner.objects, None
        kept = self.stable.board
        if self.cleaner.preset == "natural":
            shift = None
            if occl and kept is not None and kept.shape == board.shape:
                shift = writing_shift(board, kept, person)
            if self._lasting(shift, size, person is None or not person.any()):
                move = np.linalg.inv(shift[0])  # Apply the refined outline to the saved board
                self._ink = None
            elif shift is not None:
                matrix = shift[0]

                def lay(image, how=cv2.INTER_LINEAR):
                    """Transform an image so that its writing aligns with the kept writing."""
                    return cv2.warpPerspective(
                        image, matrix, size, flags=how, borderMode=cv2.BORDER_REPLICATE
                    )

                board, raw = lay(board, cv2.INTER_CUBIC), lay(raw)
                person, shadow, objects = (
                    None if m is None else lay(np.uint8(m), cv2.INTER_NEAREST) > 0
                    for m in (person, shadow, objects)
                )
            if native and move is None:
                board = self._steady_ink(board, person)
        if self.cleaner.preset == "scan":
            scan, board = (None if img is None else soften(img) for img in (scan, board))
        return Cleaned(
            raw,
            corners,
            started,
            time.perf_counter() - t,
            segment * 1000,
            person,
            objects,
            shadow,
            move,
            scan,
            board,
        )

    def close(self):
        """Stop the worker threads and release the person model."""
        for worker in (self._worker, self._mask_worker):
            if worker is not None:
                worker.shutdown()
        self._worker = self._job = self._mask_worker = self._mask_job = None
        if self.segmenter is not None:
            self.segmenter.close()
            self.segmenter = None

    @property
    def lens_angle(self) -> float:
        """Return the horizontal field of view of the camera in degrees."""
        return float(np.degrees(2 * np.arctan(self.lens.size[0] / 2 / self.lens.K[0, 0])))

    def _covered(self, corners) -> bool:
        """Return whether a person covers more than one corner region of this board."""
        m = self._mask
        if m is None or m.person is None or time.monotonic() - m.started > 0.5:
            return False
        board = np.zeros(m.person.shape, np.uint8)
        cv2.fillConvexPoly(board, np.int32(corners / 8), 1)
        return m.person[board > 0].sum() > 0.015 * board.sum()

    def _clear(self, det) -> bool:
        """Return whether the whole board was detected without a person in front of it.

        In a recorded clip, such detections scored 0.95 to 1.04. Detections with a person in front
        scored 0.95 or less.
        """
        return det.score >= 0.97 and not det.weak and not self._covered(det.corners)

    def _keep_outline(self, frame, det, prior, found, relocated, obstructed, trusted):
        """Decide whether a new outline replaces the current one while a person may cover the board.

        With a stationary camera and board, a different outline can only be caused by an object in
        front, such as a chair or sleeve that is aligned with the board edge. The current outline is
        then kept.
        """
        person = self._person_tiles()
        # A slight expansion with the same board boundary can include a stand post or furniture.
        grown = cv2.contourArea(np.float32(det.corners)) / max(
            cv2.contourArea(np.float32(prior)), 1.0
        )
        if 1 < grown < 1.1 and ends_there(frame, prior):
            self._better.clear()
            return prior, False, False, trusted
        if not self._proven and self._clear(det):
            # An initial lock through occlusion may have an inaccurate outline.
            # Require repeated clear detections before replacing it.
            self._better.append(det.corners)
            if len(self._better) == self._better.maxlen:
                agreed = np.median(np.stack(self._better), axis=0).astype(np.float32)
                if max(max_corner_distance(q, agreed) for q in self._better) < 3:
                    self._better.clear()
                    return agreed, True, False, True
            return prior, False, False, trusted
        self._better.clear()
        if not self._proven and det.score >= 0.85:  # Allow weak candidates during occlusion
            self._finds.append(det.corners)
            usual = usual_corners(self._finds)
            # A person can hide some corners. Displacement of all corners indicates camera
            # movement.
            if (
                usual is not None
                and cv2.contourArea(usual) > 1.03 * cv2.contourArea(prior)
                and np.sort(np.linalg.norm(usual - det.corners, axis=1))[1]
                < 0.02 * quad_diagonal(usual)
            ):
                self._finds.clear()
                self._voted = True
                return usual, True, False, True
            # A clear detection can be slightly smaller if a board moved during occlusion and
            # the previous outline included its stand.
            if not det.weak and not self._covered(prior):
                usual = usual_corners(list(self._finds)[-20:])
                diagonal = quad_diagonal(prior)
                if (
                    usual is not None
                    and 0.012 < max_corner_distance(usual, prior) / diagonal < 0.04
                ):
                    self._finds.clear()
                    self._voted = True
                    return usual, True, False, True
        if self._view.same(frame, prior, person) and (
            self._view.changed > 0.1 or self._covered(prior)
        ):
            return prior, False, False, trusted
        if relocated and self._view.room and self._covered(prior):
            # With a fixed camera, require consistent corner motion to accept a board move.
            # Uneven changes can result from a person hiding one side.
            moved = det.corners - prior
            if np.linalg.norm(
                moved - np.median(moved, axis=0), axis=1
            ).max() > 0.08 * quad_diagonal(prior):
                return prior, False, True, trusted
        return found, relocated, obstructed, trusted

    def _follow_push(self, frame, prior) -> bool:
        """Follow a board or camera that moved while a person covers one side.

        The surrounding room is not used as evidence, because it also changes when furniture is
        moved.
        """
        moved = self._pushed.find(frame, self._person_small(), time.monotonic(), self.K)
        if moved is None:
            return False
        pushed = max_corner_distance(moved, prior) > 0.015 * quad_diagonal(prior)
        # Keep the saved writing behind foreground when refining the same board lock.
        self.tracker.corners = moved if pushed else prior
        self._proven &= not pushed
        self.tracker.keep()
        self._view.remember(frame, self._person_tiles())
        return True

    def _lit(self, view):
        """Return the board with the light of the room for viewers. The kept board stays white."""
        paper = self.cleaner.paper
        if view is None or paper is None or self.cleaner.preset != "natural" or view.ndim != 3:
            return view
        # Smooth colour updates so a nearby hand cannot make the background flicker.
        self._paper = paper if self._paper is None else self._paper + 0.03 * (paper - self._paper)
        return room_light(view, self._paper)

    def _person_small(self):
        """Return the reduced person mask if it is less than half a second old."""
        m = self._mask
        return m.person if m is not None and time.monotonic() - m.started < 0.5 else None

    def _person_tiles(self):
        """Return the tiles covered by a person if they are less than half a second old."""
        m = self._mask
        return m.tiles if m is not None and time.monotonic() - m.started < 0.5 else None

    # Live controls
    def reset(self) -> None:
        """Discard the current board and start a new search."""
        self.manual = None
        self.cleaner.quality = self._person = None
        self._unprotected_view = None
        self._last_pose = None
        self.tracker.reset()
        self.reference = BoardReference()
        self.stable.reset()
        if self.monitor:
            self.monitor.reset()

    def set_calibration(self, calibration, path):
        """Apply a lens calibration. Data in the previous pixel coordinates is discarded and the
        board history is kept.
        """
        self.reset()
        self.stack.reset()
        self.strokes.reset()
        self.sharp.reset()
        self.shape = ShapeLock(self.s.output.long_side, self.model, self.s.board.aspect)
        self.K = self.undistort = None
        self.lens = BoardLens(self.lens.aspect)
        self.calibration = calibration
        self.s.camera.calibration = path

    def set_far(self, far: bool) -> None:
        """Enable or disable far mode."""
        self.s.detect.far = far
        self.finder.set_far(far)
        # Far mode averages 4 frames before cleaning.
        self.stack = FrameStack(
            max(self.s.clean.stack_frames, 4) if far else self.s.clean.stack_frames
        )

    def set_corners(self, corners) -> None:
        """Use the given corners in place of detection.

        The corners are in frame pixels and in any order. They stay active until clear_corners(),
        reset() or a movement of the camera.
        """
        self.manual = order_corners(np.asarray(corners, np.float32))
        self._manual_n += 1

    def clear_corners(self) -> None:
        """Return to automatic detection."""
        self.manual = None
        self.cleaner.quality = self._person = None
        self._unprotected_view = None
        self._last_pose = None
        self.tracker.reset()
        self.reference = BoardReference()

    def set_method(self, method: str) -> None:
        """Select the detection method: auto, aruco or edges."""
        self.s.detect.method = method
        self.finder.method = method
        self.tracker.reset()
        self.reference = BoardReference()

    def process(self, frame: np.ndarray, now: float | None = None) -> FrameResult:
        """Process one camera frame and return the clean board.

        1. Correct the lens distortion if a calibration is available.
        2. Find the board (detect/).
        3. Track the corners (track.py).
        4. Keep the last clear board if the board is not visible.
        5. Rectify the board with a homography (warp_board in track.py).
        6. Clean the writing (enhance.py).
        7. Keep the writing behind a person (occlusion.py).
        8. Draw the translucent person and update the history.

        `now` is the time in seconds for recorded clips. None selects the clock of a live camera.
        """
        r = FrameResult()
        tm = r.timings
        t0 = time.perf_counter()

        # Some external cameras and capture cards provide grayscale or BGRA.
        if frame.ndim == 2 or frame.shape[2] == 1:
            frame = r.frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = r.frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        # Undistort the camera frame before measuring board geometry.
        if self.calibration is not None:
            h, w = frame.shape[:2]
            if self.undistort is None or self.undistort.size != (w, h):
                from .calibrate import Undistorter

                self.undistort = Undistorter(self.calibration, (w, h))
                self.K = self.shape.K = self.undistort.cal.K
            frame = r.frame = self.undistort(frame)
            tm["undistort"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()

        # Check for a covered camera or a change in camera position.
        if self.monitor:
            r.camera = self.monitor.check(frame)
            if r.camera == "moved":
                # Phase correlation sees moving people too. Only a confirmed board
                # displacement can discard the saved image.
                self.monitor.accept_current(frame)
                if self.manual is not None:
                    self.clear_corners()
                    r.warnings.append("camera moved: re-locking")
                else:
                    r.camera = "ok"
            elif r.camera == "black":
                r.warnings.append("camera image is black (covered or too dark)")
        t1 = time.perf_counter()
        tm["monitor"] = (t1 - t0) * 1000

        if self.manual is not None:
            # Skip detection while manual corners are active.
            r.status, r.method, r.corners = "manual", "manual", self.manual.copy()
            lock = ("manual", self._manual_n)  # A manual edit resets the shape and saved board
            tm["detect"] = 0.0
        elif (
            now is None
            and self.tracker.corners is not None
            and self._still.age < (2 if self._steady else 9)
            and self._held[0] in ("tracking", *HELD)
            and r.camera == "ok"
            and self._view.same(frame, self.tracker.corners, self._person_tiles())
        ):
            # Reuse the tracked outline between searches. Search less frequently during occlusion
            # because detection is the most expensive stage.
            self._still.check(frame)
            r.detection = self._det
            r.status, r.method = self._held
            r.corners, lock = self.tracker.corners, self.tracker.locks
            tm["detect"] = (time.perf_counter() - t1) * 1000
            tm["track"] = 0.0
        else:
            prior = self.tracker.corners
            resized = self.reference.shape is not None and self.reference.shape != frame.shape[:2]
            unchanged = self._still.check(frame)
            if not (unchanged and self._steady and prior is not None and not resized):
                self.finder.unsure = not self._steady
                # Search the full frame as well as the local region until the lock is confirmed.
                self._searches += 1
                anew = resized or (not self._proven and (self._better or self._searches % 8 == 0))
                self._det = self.finder.find(frame, prior=None if anew else prior)
                self._still.searched()
            det = self._det
            r.detection = det
            tm["detect"] = (time.perf_counter() - t1) * 1000
            trusted = (
                det is not None
                and det.method == "aruco"
                and (det.markers >= 3 or self.model is None)
            )
            found = det.corners if det else None
            relocated = obstructed = visible_ink = False
            if det and det.method == "edges" and self.tracker.fixed_camera:
                found, relocated, obstructed = self.reference.check(frame, found, prior, det.score)
                if found is not None and (prior is None or relocated):
                    plausible, visible_ink = self.reference.inspect_surface(
                        frame, found, strict=det.weak
                    )
                    if (
                        not plausible
                        or (det.second_look and not visible_ink)
                        or (det.weak and det.score < 0.9 and not plain_surface(frame, found))
                    ):
                        found = None
            elif det is None and self.tracker.fixed_camera and self.finder.method != "aruco":
                score, visible = self.reference.evidence(frame, prior)
                if visible:
                    found = prior
                    # Partial agreement protects the old pose only. Never
                    # sample a new scan through a largely covered board.
                    obstructed = score < self.reference.in_place
            if (
                det is not None
                and det.method == "edges"
                and prior is not None
                and self.tracker.fixed_camera
                and not resized
                and max_corner_distance(det.corners, prior) > 3
            ):
                found, relocated, obstructed, trusted = self._keep_outline(
                    frame, det, prior, found, relocated, obstructed, trusted
                )
            else:
                self._better.clear()
                if (
                    det is not None
                    and prior is not None
                    and (det.method == "aruco" or self._clear(det))
                ):
                    self._proven = True
            # Update the tracker, which smooths accepted corners and handles outliers and relocks.
            r.status = self.tracker.update(
                found,
                trusted=trusted,
                relocated=relocated,
                obstructed=obstructed,
                visible_ink=visible_ink,
            )
            self._steady = r.status == "tracking"
            if self._steady:
                self.reference.steady += 1
                self.reference.rival = 0
            if r.status in ("locked", "relocked"):
                self._proven, self._voted = trusted and not self._voted, False
                self._finds.clear()  # Clear candidates from the previous board position
                if det.method == "edges":
                    self.reference.align(
                        det.corners,
                        self.tracker.corners,
                        weak=det.weak,
                        cut=cut_side(det.corners, *frame.shape[1::-1]) is not None,
                    )
                if self.monitor:
                    self.monitor.accept_current(frame)
                if r.status == "relocked" and (relocated or trusted):
                    r.camera = "moved"
                    r.warnings.append("camera moved: re-locking")
            tm["track"] = (time.perf_counter() - t1) * 1000 - tm["detect"]
            r.corners = self.tracker.corners
            r.method = det.method if det else ("ink" if found is not None else "-")
            lock = self.tracker.locks
            # Update the comparison reference only when detection agrees with the current pose.
            # A false match after a move can otherwise reinforce an incorrect outline.
            sure = (
                r.corners is not None
                and not obstructed
                and (
                    r.status in ("locked", "relocked")
                    or self._steady
                    and (
                        det is None
                        or max_corner_distance(det.corners, r.corners)
                        < 0.02 * quad_diagonal(r.corners)
                    )
                )
            )
            if sure:
                self._view.remember(frame, self._person_tiles())
                self._pushed.remember(frame, r.corners, self._person_small())
            elif now is None and prior is not None and self._follow_push(frame, prior):
                r.status, r.corners, self._steady = "tracking", self.tracker.corners, True
            self._held = r.status, r.method
        t2 = time.perf_counter()
        # Continue updating through foreground occlusion when the board pose is verified.
        # Otherwise, display the last clear scan.
        covered = r.status in HELD and self.manual is None and self.tracker.fixed_camera
        if (
            covered
            and self.s.occlusion.enabled
            and r.corners is not None
            and r.camera == "ok"
            and self.stable.board is not None
            and lock == self._lock_id
            and self._view.same(frame, r.corners, self._person_tiles())
        ):
            # Keep the current lock while a person covers an edge of a stationary board.
            r.status, held = "tracking", False
            self.tracker.keep()
        else:
            held = covered or (
                r.camera == "black" and self.manual is None and self.tracker.fixed_camera
            )
        # Retain the last scan for display and export, even after stale corners are hidden.
        if r.corners is None or held:
            if r.corners is not None:
                self.sharp.pause()
            else:
                self.sharp.reset()
            self.stack.reset()
            self.strokes.reset()
            if self.history is not None:
                self.history.pause()
            last = self.stable.board if self.s.occlusion.enabled else self._unprotected_view
            if (
                now is None
                and self.segmenter is not None
                and r.corners is not None
                and last is not None
                and r.camera == "ok"
            ):
                # Use foreground location to verify that the board stayed in place and end the hold.
                self._follow_person(frame, r.corners, last.shape[1::-1])
            if last is not None:
                r.board_clean, r.board_view = last, self._lit(last)
                r.size = last.shape[1::-1]
                if r.status == "occluded":
                    r.pose = self._last_pose
                r.warnings.append("showing last clear board")
            tm["total"] = (time.perf_counter() - t0) * 1000
            return r

        new_lock = lock != self._lock_id
        if new_lock:
            self.strokes.reset()
            self.cleaner.quality = self._person = None
            self.stack.reset()
            self.sharp.reset()
            self._lock_id = lock
            if r.method == "edges" and self.reference.same_board and self.stable.board is not None:
                self.shape.retain(self.stable.board.shape[1::-1], lock)
            else:
                self.stable.reset()
        h, w = frame.shape[:2]
        size = self.shape.update(r.corners, lock, (w, h))
        r.size, r.aspect_source = size, self.shape.source
        if (
            not new_lock
            and self.stable.board is not None
            and self.stable.board.shape[1::-1] != size
        ):
            self.stable.resize(size)
        # Estimate board pose from the four corners.
        r.pose = board_pose(
            r.corners, (w, h), self.K, (self.model.width, self.model.height) if self.model else None
        )
        if not new_lock and self.tracker.fixed_camera and self._last_pose and r.pose:
            # The inferred focal length is sensitive to a pixel of corner noise.
            # Smooth the displayed angle only within this confirmed camera pose.
            r.pose.angle_deg = 0.85 * self._last_pose.angle_deg + 0.15 * r.pose.angle_deg
        cut = cut_side(r.corners, w, h)
        if cut:
            r.warnings.append(f"Board runs out of view: turn the camera {CUT_TURN[cut]}")
        elif (
            self.s.camera.auto_calibrate
            and self.calibration is None
            and self._steady
            and not covered
            and self._det is not None
            and not self._det.weak
            and self.lens.add(r.corners, (w, h))
        ):
            self.K = self.shape.K = self.lens.K
            r.notice = f"Camera calibrated from the board: lens {self.lens_angle:.0f} degrees wide"
        self._last_pose = r.pose
        # Rectify the board using the current homography.
        r.board_raw = warp_board(frame, r.corners, size)
        if new_lock:
            self.reference.remember(r.board_raw, frame.shape[:2])
        t3 = time.perf_counter()
        tm["warp"] = (t3 - t2) * 1000

        # Average up to eight samples when the board occupies few camera pixels.
        # Eight independent samples reduce random noise by about sqrt(8).
        stacked = r.board_raw
        # Average aligned camera frames before rectifying. Independent warps can introduce
        # alignment errors. Natural mode also averages larger boards and omits deconvolution.
        limit = 0.9 if self.cleaner.preset == "natural" else 0.5
        native = native_size(r.corners, size, limit) if self.s.clean.deblur else None
        if native:
            self.sharp.add(frame, r.corners)
        else:
            if self.sharp.frames:
                self.sharp.reset()
            if self.stack.n > 1:
                self.stack.add(r.board_raw, r.corners)
        occl = self.s.occlusion.enabled
        ready = self.stable.board is not None and self.stable.board.shape == r.board_raw.shape
        sample = not occl or not ready or self.stable.due(now)
        live = now is None and occl
        if live:
            # Reduce the refresh rate after two seconds without a visible change.
            clock = time.monotonic()
            if not self._still.quiet:
                self._changed = clock
            if ready and clock - self._changed > 2:
                sample = clock - self.stable._last_sample > 0.6
            elif self.segmenter is not None and ready:
                self._follow_person(frame, r.corners, size)
        # Run cleaning in the background during live capture. Wait for the result
        # on initial acquisition and while processing recorded clips.
        background = live and ready and not new_lock
        key = (lock, size, self.cleaner.preset)
        done = None
        if self._job is not None and (self._job.done() or not background or self._job_key != key):
            job, self._job = self._job, None  # Report each failed job once
            finished = job.result()
            if background and self._job_key == key:
                done = finished
        if done is None and sample and self._job is None:
            mean = origin = None
            if native:
                mean, origin = (
                    (
                        self.sharp.float_mean()
                        if self.cleaner.preset in ("scan", "natural")
                        else self.sharp.mean()
                    ),
                    self.sharp.origin,
                )
                mean = mean.copy() if background else mean
            elif self.stack.n > 1:
                stacked = self.stack.mean()
            args = (
                frame,
                r.board_raw,
                stacked,
                mean,
                origin,
                r.corners.copy(),
                size,
                native,
                r.pose.angle_deg if r.pose else None,
                occl,
            )
            if background:
                if self._worker is None:
                    self._worker = ThreadPoolExecutor(1, "clean")
                self._job, self._job_key = self._worker.submit(self._clean, *args), key
            else:
                done = self._clean(*args)
        cleaned_now = done is not None
        person = None
        if not cleaned_now:
            r.board_clean = self.stable.board
        else:
            if done.scan is not None:
                scan = done.scan
                if occl and self.tracker.fixed_camera:
                    scan = self.strokes.update(scan, done.corners)
                else:
                    self.strokes.reset()
                cleaned = cv2.resize(scan, size, interpolation=cv2.INTER_CUBIC)
            else:
                self.strokes.reset()
                cleaned = done.board
            person = done.person
            r.board_clean = _blank_edge(cleaned)
            if self.segmenter is not None:
                tm["segment"] = done.segment_ms
        t4 = time.perf_counter()
        tm["clean"] = (t4 - t3) * 1000
        if cleaned_now and now is None:
            # Reduce cleaning to 5–8 samples per second according to processing time
            # to preserve responsive detection and tracking.
            wanted = min(0.2, max(self._sample_dt, 1.5 * done.seconds))
            self.stable.sample_dt += 0.3 * (wanted - self.stable.sample_dt)

        view = r.board_clean
        # Update the saved board only in regions that pass the foreground and stability checks.
        if occl:
            if cleaned_now:
                if done.move is not None and self.stable.board is not None:
                    self.stable.move(done.move)
                view = self.stable.update(
                    r.board_clean,
                    done.raw,
                    now=done.started if now is None else now,
                    person_mask=person,
                    hold=done.objects,
                    covered=covered,
                    shadow=done.shadow,
                )
            else:
                view = self.stable.board
            if cleaned_now:
                self._person = self.stable.person_mask(size)
                if person is not None and person.any():
                    # Use the motion silhouette too when the model misses
                    # part of an arm or the person is small in the frame.
                    self._person = person if self._person is None else (person | self._person)
                    if self._person.mean() > 0.6:
                        self._person = None
                self._obstructed = self._person is not None or (person is not None and person.any())
                if self._obstructed:
                    self.strokes.exclude(self._person if self._person is not None else person)
                    # Continue averaging in natural mode while changed cells wait to settle.
                    if self.cleaner.preset != "natural":
                        self.sharp.pause()
                    self.stack.reset()
            r.person = self._person
            # Composite the optional person outline over the saved board.
            m, matte = self._mask, None
            if (
                live
                and m is not None
                and m.board.shape == r.board_raw.shape[:2]
                and time.monotonic() - m.started < 1
            ):
                # Use the latest mask and exclude regions identified as moving shadows.
                r.person = m.board if m.board.any() else None
                matte = m.matte
            if self.s.occlusion.ghost and matte is not None:
                paper = self.cleaner.paper
                view = person_overlay(
                    view, m.raw, matte, (200, 200, 200) if paper is None else paper, GHOST
                )
            elif self.s.occlusion.ghost:
                view = ghost_overlay(
                    view,
                    r.board_raw,
                    r.person,
                    strength=GHOST,
                    outline=None,
                    ink_on_top=self.cleaner.preset != "dark",
                )
        if occl and cleaned_now and not new_lock and not covered and self.manual is None:
            self.reference.remember(self.stable.board_raw, frame.shape[:2])
        self._unprotected_view = None if occl else view
        r.board_view = self._lit(view)
        if self.history is not None and occl and self.stable.board is not None:
            # Use the person-free image when measuring ink for history.
            self.history.dark = self.cleaner.preset == "dark"
            r.saved = self.history.update(
                self.stable.board, now, epoch=self.stable.resets, obstructed=self._obstructed
            )
        t5 = time.perf_counter()
        tm["occlusion"] = (t5 - t4) * 1000
        tm["total"] = (t5 - t0) * 1000

        # Warn when the board has too few camera pixels for legible handwriting.
        if self.model is not None:
            c = r.corners
            top = np.linalg.norm(c[1] - c[0])
            bottom = np.linalg.norm(c[2] - c[3])
            r.px_per_cm = float(min(top, bottom) / self.model.width)
            if r.px_per_cm < 2.0:
                r.warnings.append(
                    f"board is small in the image ({r.px_per_cm:.1f} px/cm): "
                    "handwriting may be unreadable; move closer or zoom in"
                )
        r.quality = self.cleaner.quality
        if r.quality and r.quality.hint != "Board in view":
            r.warnings.append(r.quality.hint)
        if self.cleaner.last_glare_frac > 0.08:
            r.warnings.append("strong glare on the board")
        return r


def usual_corners(finds, need=12) -> np.ndarray | None:
    """Return the outline formed by the most frequent position of every corner, or None.

    People cover different corners at different times and their edges move. The corners of the board
    do not move.
    """
    if len(finds) < need:
        return None
    finds = np.stack(finds)
    near = 0.012 * quad_diagonal(finds[-1])
    corners = []
    for spots in finds.swapaxes(0, 1):
        close = np.linalg.norm(spots[:, None] - spots[None], axis=2) < near
        best = close[close.sum(axis=1).argmax()]
        if best.sum() < need:
            return None
        corners.append(np.median(spots[best], axis=0))
    corners = np.float32(corners)
    return corners if cv2.isContourConvex(corners) else None


def ends_there(frame: np.ndarray, corners: np.ndarray) -> bool:
    """Return whether at least half of every side is a straight edge that is brighter inside."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return bool(
        kernels.side_support(
            gray, np.float32(corners), max(3.0, 0.004 * gray.shape[1]), 12.0, 48
        ).min()
        >= 0.5
    )


class SameView:
    """Detection of movement of the camera or the board.

    The frame is compared in tiles with the last frame in which the board was found. A person
    changes only the covered tiles. A movement of the camera or the board changes the detail of all
    tiles.
    """

    TILE, WIDTH = 24, 480

    def __init__(self):
        """Create a comparison without a reference."""
        self.reference = None
        self.changed = 0.0  # Fraction of written tiles that differ from the reference
        self.room = False  # Whether the surrounding room still matches the reference

    def _blocks(self, frame):
        """Divide the frame into tiles of 24 pixels and normalise the fine detail of each tile."""
        n = self.TILE
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(
            shrink(frame, (self.WIDTH, max(n, round(self.WIDTH * h / w)))), cv2.COLOR_BGR2GRAY
        )
        # Use fine detail to distinguish small displacements.
        fine = np.float32(gray)
        fine -= cv2.GaussianBlur(fine, (0, 0), 2)
        rows, cols = gray.shape[0] // n, self.WIDTH // n
        b = (
            fine[: rows * n, : cols * n]
            .reshape(rows, n, cols, n)
            .swapaxes(1, 2)
            .reshape(rows, cols, -1)
        )
        b = b - b.mean(axis=2, keepdims=True)
        return b, np.sqrt((b * b).mean(axis=2)), frame.shape[:2]

    def tiles(self, mask):
        """Convert a person mask from camera pixels to tiles, with a margin of one tile for
        movement.
        """
        h, w = mask.shape[:2]
        rows = max(self.TILE, round(self.WIDTH * h / w)) // self.TILE
        small = shrink(np.uint8(mask[2::4, 2::4]) * 255, (self.WIDTH // self.TILE, rows))
        return cv2.dilate(small, np.ones((3, 3), np.uint8)) > 0

    def remember(self, frame, person=None) -> None:
        """Store the frame as the reference.

        `person` marks the tiles that are covered. Their background is unknown and must not be
        compared later, because an uncovered board would otherwise appear to have moved.
        """
        self.reference = self._blocks(frame)
        detail = self.reference[1]
        if person is not None and person.shape == detail.shape:
            detail[person] = 0

    @staticmethod
    def _frame_in_place(corners, look, match) -> bool | None:
        """Return whether the frame of the board is in its previous position, or None if it is not
        visible.

        In recorded clips, a side of a stationary board agreed completely. After a movement of 6 px,
        the sides perpendicular to the movement did not agree.
        """
        ends = np.int32(np.floor(corners)).tolist()
        seen = []
        for a, b in zip(ends, ends[1:] + ends[:1]):
            side = np.zeros(look.shape, np.uint8)
            cv2.line(side, a, b, 1)
            side = look & (side > 0)
            seen.append(match[side].mean() > 0.5 if side.sum() >= 3 else None)
        # Require edge agreement in two directions because translation along one edge can leave
        # it unchanged. A third edge may be occluded by foreground missed by the model.
        if (seen[0] or seen[2]) and (seen[1] or seen[3]):
            return True
        return False if False in seen else None

    def same(self, frame, corners, person=None) -> bool:
        """Return whether the camera and the board are in the same position as in the reference."""
        self.room = False
        if self.reference is None or self.reference[2] != frame.shape[:2]:
            return False
        before, detail, (h, w) = self.reference
        after, now, _ = self._blocks(frame)
        match = (before * after).mean(axis=2) > 0.9 * np.maximum(detail * now, 1e-6)
        look = detail > 2  # Blank tiles carry little evidence of alignment
        # In one recorded clip, agreement was at least 0.47 under occlusion and at most 0.22
        # after a shift of 4 px.
        need = 0.35
        if person is not None and person.shape == look.shape:
            look, need = look & ~person, 0.4
        board = np.zeros(look.shape, np.uint8)
        cv2.fillConvexPoly(board, np.int32(np.floor(corners * (self.WIDTH / w / self.TILE))), 1)
        # Exclude straight board edges that provide no evidence about motion along their length.
        edge = np.zeros(look.shape, np.uint8)
        cv2.polylines(edge, [np.int32(np.floor(corners * (self.WIDTH / w / self.TILE)))], True, 1)
        on = (detail > 2) & (board > 0) & (edge == 0)
        self.changed = 1 - float(match[on].mean()) if on.any() else 0.0
        inside, outside = look & (board > 0) & (edge == 0), look & (board == 0) & (edge == 0)
        # Check both board and room. When the room agrees, allow board differences from new ink
        # or shadows. Require stronger agreement when foreground leaves less of the room visible.
        room, agree = outside.sum(), match[outside].mean() if outside.any() else 0.0
        self.room = steady = bool((room >= 12 and agree > 0.6) or (room >= 5 and agree >= 0.8))
        if room >= 4 and agree < need:
            return False
        # Faint ink may provide too little signal for registration. Where the position of the
        # person is known, use visible frame edges as evidence of the pose.
        in_place = (
            self._frame_in_place(corners * (self.WIDTH / w / self.TILE), look, match)
            if steady and person is not None
            else None
        )
        if in_place is False:
            return False
        if (
            in_place is None
            and inside.sum() >= 4
            and match[inside].mean() < (0.32 if steady else need)
        ):
            return False
        if look.sum() < 6:
            return False
        if steady:
            # Update the ink reference for new writing. Keep the room reference from the last search
            # so gradual camera motion remains detectable.
            fresh = (board > 0) & (edge == 0)
            if person is not None and person.shape == look.shape:
                fresh &= ~person
            before[fresh], detail[fresh] = after[fresh], now[fresh]
        return True


class StillPicture:
    """Detection of an unchanged frame, which allows the board search to be skipped.

    The search is the slowest stage and runs only on every sixth frame of an unchanged picture.
    Averages of 8x8 pixels suppress sensor noise. A movement of one third of a pixel at a strong
    edge counts as a change.
    """

    LEVELS, FRAMES = 5, 5

    def __init__(self):
        """Create a comparison without a reference."""
        self.reference = self.current = None
        self.age = 0
        self.quiet = False  # Previous stability check found no change

    def check(self, frame) -> bool:
        """Return whether the frame matches the one used for the last search."""
        h, w = frame.shape[:2]
        self.current = cv2.resize(frame, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        self.age += 1
        self.quiet = (
            self.reference is not None
            and self.reference.shape == self.current.shape
            and cv2.norm(self.reference, self.current, cv2.NORM_INF) <= self.LEVELS
        )
        return self.quiet and self.age <= self.FRAMES

    def searched(self) -> None:
        """Use the current frame as the reference after a search."""
        self.reference, self.age = self.current, 0


def _blank_edge(board: np.ndarray, frac: float = 0.01) -> np.ndarray:
    """Fill the outer 1% of the board with the colour of the bare board.

    Corners that lie a few pixels outside the board include a strip of the wall, which would appear
    as a coloured line after cleaning.
    """
    m = max(2, round(frac * max(board.shape[:2])))
    out = board.copy()  # Some cleaning modes return the input array
    paper = np.median(out[m::16, m::16], axis=(0, 1))
    out[:m], out[-m:], out[:, :m], out[:, -m:] = paper, paper, paper, paper
    return out
