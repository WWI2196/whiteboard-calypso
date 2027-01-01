"""Preservation of writing behind a person, and the translucent person overlay.

StableBoard keeps a copy of the board and updates only regions that have been stationary for some
time. A moving person is not copied, and covered writing remains visible. The method is adapted from
the StableBoard class of clemuuuu/Whiteboard_scanner (MIT):

  * Motion is measured on the rectified camera image. Cleaning would make a person almost white
    and therefore apparently stationary.
  * A grid cell is copied after it has been stationary for `still_seconds`.
  * A cell with a large change, such as a person standing still, must remain stationary for
    `object_seconds`.
  * A changed region with any moving part, such as a writing arm, is blocked completely.

This project adds time-based settings that do not depend on the frame rate, an optional person mask
from MediaPipe, a C++ implementation of the copy loop and a translucent overlay that shows where the
person stands and points.
"""

from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np

from .geometry import shrink
from .native import kernels


class StableBoard:
    """Copy of the board that keeps the writing behind a person.

    The board is divided into cells: 128 x 80 with the person model and 32 x 20 without it. The
    cells are checked about eight times per second. A covered or moving cell keeps its previous
    content. A clear and stationary cell receives the new content.
    """

    REFRESH = 8  # Samples between refreshes of stationary cells (about 1 s)

    def __init__(
        self,
        still_seconds: float = 1.0,
        object_seconds: float = 3.0,
        sample_hz: float = 8.0,
        grid: tuple[int, int] = (32, 20),
        pixel_threshold: int = 25,
        motion_fraction: float = 0.01,
        blob_threshold: int = 20,
        object_threshold: int = 30,
        object_fraction: float = 0.15,
        diff_thresh: float = 1.5,
        sharp_threshold: float = 0.05,
    ):
        """Create an empty board.

        `still_seconds` is the time a cell must be stationary before it is copied. `object_seconds`
        is the longer time for a large new shape, which can be a person.
        """
        self.sample_dt = 1.0 / sample_hz
        self.n_frames = max(2, int(round(still_seconds * sample_hz)))
        self.n_object = max(1, int(round(object_seconds * sample_hz)))
        self.n_second = max(1, int(round(sample_hz)))
        self.grid = grid
        self.pixel_threshold = pixel_threshold
        self.motion_fraction = motion_fraction
        self.blob_threshold = blob_threshold
        self.object_threshold = object_threshold
        self.object_fraction = object_fraction
        self.diff_thresh = diff_thresh
        self.sharp_threshold = sharp_threshold
        self._open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        self.resets = -1  # Board history uses this counter to detect resets
        self.reset()

    def reset(self) -> None:
        """Discard the kept board."""
        self.resets += 1
        self.buffer: deque = deque(maxlen=self.n_frames)
        self.board: np.ndarray | None = None
        self._paper_colour = None
        self.board_raw: np.ndarray | None = None
        self.still = np.zeros((self.grid[1], self.grid[0]), np.int32)
        self._foreground = None
        self.person_small: np.ndarray | None = (
            None  # Person silhouette at motion detection resolution
        )
        self.cells_copied = 0
        self._model_cover = None
        self._last_sample = -1e9
        self._samples = 0
        self._bounds = None

    def resize(self, size: tuple[int, int]) -> None:
        """Resize the kept board and preserve covered pixels when the aspect ratio is updated."""
        board = cv2.resize(self.board, size, interpolation=cv2.INTER_LINEAR)
        raw = cv2.resize(self.board_raw, tuple(max(8, n // 4) for n in size))
        foreground = self._foreground
        colour = self._paper_colour
        self.reset()
        self.board, self.board_raw = board, raw
        self._paper_colour = tuple(cv2.resize(c, raw.shape[::-1]) for c in colour)
        self.buffer.append(raw.copy())
        if foreground is not None:
            self._foreground = cv2.resize(
                foreground.astype(np.uint8), raw.shape[::-1], interpolation=cv2.INTER_NEAREST
            ).astype(bool)

    def move(self, matrix: np.ndarray) -> None:
        """Transform all stored images after a correction of the outline."""
        h, w = self.board.shape[:2]
        sh, sw = self.board_raw.shape
        down = np.diag([sw / w, sh / h, 1.0])
        small = down @ matrix @ np.linalg.inv(down)

        def warp(image, m):
            """Transform one stored image."""
            return cv2.warpPerspective(
                image, m, image.shape[1::-1], borderMode=cv2.BORDER_REPLICATE
            )

        self.board = warp(self.board, matrix)
        self.board_raw = warp(self.board_raw, small)
        self._paper_colour = tuple(warp(c, small) for c in self._paper_colour)
        self.buffer = deque((warp(g, small) for g in self.buffer), maxlen=self.n_frames)
        self._foreground = self._model_cover = None

    @staticmethod
    def _small_gray(raw: np.ndarray) -> np.ndarray:
        """Return a slightly blurred grey copy at a quarter of the size for motion detection."""
        h, w = raw.shape[:2]
        g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(g, (5, 5), 0)

    @staticmethod
    def _chroma(raw, size):
        """Return the colour relative to the bare board, independent of a global colour cast."""
        small = cv2.resize(raw, size, interpolation=cv2.INTER_AREA)
        _, red, blue = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb))
        for channel in (red, blue):
            offset = 128 - int(np.median(channel[::4, ::4]))
            cv2.add(channel, offset, dst=channel)
        return red, blue

    def _clothing(self, diff, size, changed):
        """Return regions with a broad colour change that starts at an edge of the board.

        Clothing can cover writing without a change in brightness. Narrow coloured strokes are
        ignored.
        """
        # A face or sleeve can match board luminance. Accept a weak chroma change
        # only when it connects to an area with strong luminance change.
        colour = cv2.compare(diff, 6, cv2.CMP_GT)
        if cv2.countNonZero(colour) < 0.002 * colour.size:
            return np.zeros_like(colour, dtype=bool)
        mask = cv2.bitwise_or(colour, changed)
        # Bridge narrow stripes where underlying ink matches the foreground.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open_k)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        x, y, w, h, area = stats.T
        edge = (x == 0) | (y == 0) | (x + w == size[0]) | (y + h == size[1])
        seeds = labels[(changed > 0) | (diff > 18)]
        supported = np.bincount(seeds, minlength=len(area)) > 0.001 * mask.size
        keep = edge & supported & (area > 0.01 * mask.size) & (area < 0.6 * mask.size)
        keep[0] = False
        return keep[labels] & (colour > 0)

    def _cell_bounds(self, H, W, h, w):
        """Return the cell boundaries in the full board and in the reduced copy."""
        if self._bounds is None or self._bounds[0] != (H, W, h, w):
            gx, gy = self.grid
            self._bounds = (
                (H, W, h, w),
                np.linspace(0, H, gy + 1).astype(np.int32),
                np.linspace(0, W, gx + 1).astype(np.int32),
                np.linspace(0, h, gy + 1).astype(np.int32),
                np.linspace(0, w, gx + 1).astype(np.int32),
            )
        return self._bounds[1:]

    def due(self, now: float | None = None) -> bool:
        """Return whether the next update takes a sample.

        Between samples the kept board is unchanged, so the caller does not need to clean a new one.
        """
        now = time.monotonic() if now is None else now
        return self.board is None or now - self._last_sample >= self.sample_dt

    def update(
        self,
        cleaned: np.ndarray,
        raw: np.ndarray,
        now: float | None = None,
        person_mask: np.ndarray | None = None,
        hold: np.ndarray | None = None,
        covered: bool = False,
        shadow: np.ndarray | None = None,
    ) -> np.ndarray:
        """Process the cleaned and the rectified board and return the kept board.

        person_mask  optional mask of people in board pixels
        hold         optional mask of objects in front, where the previous content is kept
        covered      a person hides one side, so a large stationary shape is treated as a person
        shadow       optional mask of regions that are only a shadow on the board
        """
        now = time.monotonic() if now is None else now
        # Initialise the saved board from the first sample, leaving foreground regions blank.
        if self.board is None or self.board.shape != cleaned.shape:
            self.reset()
            g = self._small_gray(raw)
            self._paper_colour = self._chroma(raw, g.shape[::-1])
            self.board = cleaned.copy()
            if person_mask is not None and person_mask.any():
                # No previous pixels exist here. Leave unseen areas blank
                # until the person moves and the camera can read them.
                mask = person_mask.astype(bool)
                visible = ~mask[::8, ::8]
                paper = cleaned[::8, ::8][visible]
                self.board[mask] = np.median(paper, axis=0) if paper.size else 255
                small = cv2.resize(
                    mask.astype(np.uint8), g.shape[::-1], interpolation=cv2.INTER_AREA
                )
                for channel in self._paper_colour:
                    channel[small > 0] = 128
                g[small > 0] = np.median(g[small == 0]) if (small == 0).any() else 235
            self.buffer.append(g)
            self.board_raw = g.copy()
            self._last_sample = now
            return self.board
        if now - self._last_sample < self.sample_dt:
            return self.board
        self._last_sample = now
        # Normalise against the saved board's overall brightness before motion detection.
        # Global changes from auto-exposure then leave the foreground mask stable.
        g = self._small_gray(raw)
        ref, cur = float(np.median(self.board_raw[::4, ::4])), float(np.median(g[::4, ::4]))
        if cur > 0:
            g = cv2.convertScaleAbs(g, alpha=ref / cur)
        self.buffer.append(g)
        # Show the silhouette promptly, but wait for the full motion window
        # before learning any new cells.
        warming = len(self.buffer) < self.buffer.maxlen

        gx, gy = self.grid
        # Measure per-pixel motion as the luminance range across recent samples.
        moved = (
            kernels.range_over_frames(np.ascontiguousarray(np.stack(self.buffer)))
            > self.pixel_threshold
        )
        fraction = cv2.resize(moved.astype(np.float32), (gx, gy), interpolation=cv2.INTER_AREA)
        unstable = cv2.dilate(
            (fraction > self.motion_fraction).astype(np.uint8), np.ones((3, 3), np.uint8)
        )
        seen = np.ones((gy, gx), bool)
        if person_mask is not None:  # Exclude the person from the global motion check
            seen = shrink(np.float32(person_mask), (gx, gy)) == 0
        if (
            seen.any() and unstable[seen].mean() > 0.6
        ):  # Widespread change suggests exposure, lighting or camera motion
            self.still[:] = 0
            self.person_small = None
            return self.board
        # Count consecutive stationary samples for each cell.
        self.still = np.where(unstable > 0, 0, self.still + 1).astype(np.int32)
        still = self.still.copy()

        # Compare with the saved board to detect foreground that has stopped moving.
        diff = cv2.absdiff(g, self.board_raw)
        # Use morphological opening to retain broad components and remove thin ink.
        changed = cv2.morphologyEx(
            (diff > self.object_threshold).astype(np.uint8), cv2.MORPH_OPEN, self._open_k
        )
        objects = (
            cv2.resize(changed.astype(np.float32), (gx, gy), interpolation=cv2.INTER_AREA)
            > self.object_fraction
        )
        objects = cv2.dilate(objects.astype(np.uint8), np.ones((3, 3), np.uint8))
        # Keep the entire connected component blocked when part of it is moving.
        red, blue = self._chroma(raw, g.shape[::-1])
        tint = cv2.max(
            cv2.absdiff(red, self._paper_colour[0]), cv2.absdiff(blue, self._paper_colour[1])
        )
        clothing = self._clothing(tint, g.shape[::-1], changed)
        blob = ((diff > self.blob_threshold) | clothing).astype(np.uint8)
        blocked = np.zeros((gy, gx), np.uint8)
        n_object = 1 << 30 if covered else self.n_object
        person = np.zeros_like(blob)
        n, labels = cv2.connectedComponents(blob, connectivity=8)
        if n > 1:
            motion = cv2.dilate(moved.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            # In log luminance, soft shadows form gradual ramps. Retain sharp transitions
            # typical of foreground boundaries.
            lr = cv2.log(np.float32(g) + 8) - cv2.log(np.float32(self.board_raw) + 8)
            sharpness = np.abs(lr - cv2.GaussianBlur(lr, (0, 0), 3))
            motion &= sharpness > self.sharp_threshold
            # Corner noise moves existing ink by several pixels on an
            # enlarged sheet. A person must introduce some new intensity
            # outside the range of nearby saved pixels, unlike shifted ink.
            radius = max(4, round(max(g.shape) * 0.02))
            window = np.ones((2 * radius + 1,) * 2, np.uint8)
            darker = cv2.subtract(cv2.erode(self.board_raw, window), g)
            lighter = cv2.subtract(g, cv2.dilate(self.board_raw, window))
            novel = cv2.max(darker, lighter) > self.blob_threshold
            motion &= novel
            motion |= clothing
            # Retain substantial dark bodies even after motion stops.
            # Lighter clothing can be brighter than the board. Require a
            # broad change linked to a border so an interior lighting
            # change or a real erasure does not become permanent foreground.
            solid = cv2.morphologyEx(
                (cv2.subtract(self.board_raw, g) > 65).astype(np.uint8),
                cv2.MORPH_OPEN,
                self._open_k,
            ).astype(bool)
            broad = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            broad = cv2.morphologyEx(broad, cv2.MORPH_OPEN, self._open_k)
            if broad.any():
                _, regions = cv2.connectedComponents(broad)
                rim = np.concatenate((regions[0], regions[-1], regions[:, 0], regions[:, -1]))
                attached = np.unique(rim[rim > 0])
                if attached.size:
                    body = np.isin(regions, attached)
                    # Preserve covered strokes even when they split the
                    # difference mask into disconnected pieces.
                    if body.mean() < 0.6:
                        solid |= body
                        motion |= body & (sharpness > 0.035) & novel
            if self._foreground is not None:
                motion |= solid & self._foreground
            self._foreground = None
            touched = np.unique(labels[motion & (labels > 0)])
            if touched.size:
                person = np.isin(labels, touched).astype(np.uint8)
                self._foreground = solid & (person > 0)
                blocked = (
                    cv2.resize(person.astype(np.float32), (gx, gy), interpolation=cv2.INTER_AREA)
                    > 0
                ).astype(np.uint8)
                blocked = cv2.dilate(blocked, np.ones((3, 3), np.uint8))
                self.still[blocked > 0] = 0
        else:
            self._foreground = None
        if person_mask is not None:
            # Use the MediaPipe mask to protect saved cells while the person is stationary.
            # Extend it with current differences to recover connected hands and fill brief gaps.
            pm_small = (
                cv2.resize(
                    person_mask.astype(np.float32), g.shape[::-1], interpolation=cv2.INTER_AREA
                )
                > 0.03
            )
            seeds = pm_small.copy()
            if self._model_cover is not None:
                seeds |= self._model_cover & (diff > self.blob_threshold // 2)
            self._model_cover = pm_small
            if shadow is not None:
                shadow = (
                    cv2.resize(np.uint8(shadow), g.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
                )
                seeds &= ~shadow
            if seeds.any():
                reach = cv2.dilate(np.uint8(seeds), np.ones((15, 15), np.uint8))
                edge = seeds | ((reach > 0) & (diff > self.blob_threshold // 2))
                edge = np.uint8(edge if shadow is None else edge & ~shadow)
                _, parts = cv2.connectedComponents(edge)
                pm_small = np.isin(parts, np.unique(parts[seeds]))
            person[pm_small] = 1
            pm_cells = (
                cv2.resize(pm_small.astype(np.float32), (gx, gy), interpolation=cv2.INTER_AREA) > 0
            )
            pm_cells = cv2.dilate(pm_cells.astype(np.uint8), np.ones((3, 3), np.uint8))
            # When MediaPipe detects a person, use its mask to distinguish the body from
            # connected changes such as writing and shadows.
            if pm_cells.any():
                # Chroma can reveal skin or clothing missed by the model. Hold solid changes
                # while they touch the mask, and briefly when isolated. Thin strokes update
                # immediately.
                tinted = np.uint8(tint > 7)
                solid = cv2.morphologyEx(tinted, cv2.MORPH_OPEN, self._open_k)
                _, parts = cv2.connectedComponents(
                    cv2.dilate(solid, np.ones((5, 5), np.uint8)) | np.uint8(pm_small)
                )
                cloth = solid & np.uint8(np.isin(parts, np.unique(parts[pm_small & (parts > 0)])))
                cloth = cv2.dilate(cloth, self._open_k) & (tinted | np.uint8(clothing))
                cloth, solid = (
                    cv2.resize(np.float32(m), (gx, gy), interpolation=cv2.INTER_AREA) > 0.03
                    for m in (cloth, solid)
                )
                missed = cloth | (solid & (still < self.n_second))
                blocked = np.maximum(
                    pm_cells, cv2.dilate(np.uint8(missed), np.ones((3, 3), np.uint8))
                )
                n_object = min(n_object, self.n_frames)
                self.still = still
            else:
                blocked = np.maximum(blocked, pm_cells)
            self.still[pm_cells > 0] = 0
        # An erased pen stroke is a changed component too. It cannot be a
        # person unless it has some thickness at this resolution.
        silhouette = cv2.morphologyEx(
            person, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if silhouette.any():
            fringe = cv2.dilate(silhouette, np.ones((9, 9), np.uint8))
            silhouette |= person & fringe
        self.person_small = cv2.morphologyEx(silhouette, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if warming:
            return self.board

        if hold is not None:
            covered = cv2.resize(
                np.uint8(hold), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST
            )
            covered = np.uint8(
                cv2.resize(np.float32(covered), (gx, gy), interpolation=cv2.INTER_AREA) > 0.02
            )
            blocked = np.maximum(blocked, covered)
            self.still[covered > 0] = 0
        # Update clear, stationary cells and keep their previous pixels elsewhere.
        skip = np.ascontiguousarray(np.maximum(unstable, blocked).astype(np.uint8))
        ys, xs, ys_s, xs_s = self._cell_bounds(*cleaned.shape[:2], *g.shape)
        self.cells_copied = kernels.stable_update(
            self.board,
            self.board_raw,
            np.ascontiguousarray(cleaned),
            np.ascontiguousarray(g),
            ys,
            xs,
            ys_s,
            xs_s,
            skip,
            np.ascontiguousarray(objects.astype(np.uint8)),
            np.ascontiguousarray(self.still),
            n_object,
            self.diff_thresh,
        )
        self._samples += 1
        if self._samples % self.REFRESH == 0:
            # Refresh long-stationary cells from the current sample to clear faint foreground
            # boundaries that fell below the change threshold.
            skip |= np.uint8((self.still < self.REFRESH) | (objects > 0))
            kernels.stable_update(
                self.board,
                self.board_raw,
                np.ascontiguousarray(cleaned),
                np.ascontiguousarray(g),
                ys,
                xs,
                ys_s,
                xs_s,
                skip,
                np.ascontiguousarray(objects.astype(np.uint8)),
                np.ascontiguousarray(self.still),
                n_object,
                0.0,
            )
        return self.board

    def person_mask(self, size: tuple[int, int]) -> np.ndarray | None:
        """Return the latest person silhouette at board size (w, h), or None."""
        if self.person_small is None or not self.person_small.any():
            return None
        if self.person_small.mean() > 0.6:  # Board-wide changes indicate lighting variation
            return None
        # Smooth at mask resolution before upscaling to avoid visible steps in the outline.
        m = cv2.GaussianBlur(self.person_small.astype(np.float32), (0, 0), 1.5)
        return cv2.resize(m, size, interpolation=cv2.INTER_LINEAR) > 0.5


def person_overlay(
    clean: np.ndarray, raw: np.ndarray, matte: np.ndarray, paper, strength: float
) -> np.ndarray:
    """Return the board with a translucent person behind the writing.

    `matte` is the person's share of every pixel from 0 to 1. `paper` is the colour of the bare
    board in `raw`. Division by this colour matches the lighting of the person to the cleaned board
    and prevents a grey edge where the outline is too wide.
    """
    x, y, w, h = cv2.boundingRect(np.uint8(matte > 0.01))
    if not w:
        return clean
    out = clean.copy()
    part = np.s_[y : y + h, x : x + w]
    a = matte[part] * strength
    lit = cv2.multiply(raw[part], tuple(float(250 / max(c, 60)) for c in paper) + (0,))
    seen = cv2.blendLinear(np.full_like(lit, 250), lit, 1 - a, a)
    out[part] = cv2.multiply(seen, clean[part], scale=1 / 250)
    return out


def ghost_overlay(
    clean: np.ndarray,
    raw: np.ndarray,
    mask: np.ndarray | None,
    strength: float = 0.25,
    outline=(40, 140, 255),
    ink_on_top: bool = False,
) -> np.ndarray:
    """Return the board with a faint person and an optional outline.

    Only the bounding box of the person is blended, which is about seven times faster than blending
    the whole board. With `ink_on_top`, the writing on a white board keeps its full contrast.
    """
    if mask is None or not mask.any():
        return clean
    m8 = mask.astype(np.uint8)
    x, y, w, h = cv2.boundingRect(m8)
    pad = 10  # Include three standard deviations of blur
    H, W = mask.shape
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    # Reflect at the board edge, as GaussianBlur does on the full image.
    roi_m = cv2.copyMakeBorder(m8, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)[
        y0 : y1 + 2 * pad, x0 : x1 + 2 * pad
    ].astype(np.float32)
    a = cv2.GaussianBlur(roi_m, (0, 0), 3)[pad:-pad, pad:-pad] * strength
    out = clean.copy()
    under = clean[y0:y1, x0:x1]
    if ink_on_top:
        under = np.full_like(under, 250)
    mixed = cv2.blendLinear(under, raw[y0:y1, x0:x1], 1.0 - a, a)
    if ink_on_top:
        mixed = cv2.multiply(mixed, clean[y0:y1, x0:x1], scale=1 / 250)
    out[y0:y1, x0:x1] = mixed
    if outline is None:
        return out
    contours, _ = cv2.findContours(
        m8[y0:y1, x0:x1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x0, y0)
    )
    big = [c for c in contours if cv2.contourArea(c) > 0.002 * mask.size]
    cv2.drawContours(out, big, -1, outline, 2, cv2.LINE_AA)
    return out
