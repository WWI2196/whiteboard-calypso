"""Verify candidate camera moves against the previously rectified whiteboard.

OpenCV's plane_tracker sample motivated checking a reference plane. Here the
outline already supplies the homography. Compare ink in board coordinates so
we can also recognise quarter-turns without matching features on a person.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import board_pose, camera_matrix, estimate_aspect, max_corner_distance, quad_diagonal, shrink
from .native import kernels
from .track import warp_board


def _ink(patch):
    """Highlight dark strokes independently of ambient lighting and shadows."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
    return cv2.GaussianBlur(ink[5:-5, 5:-5], (5, 5), 1)


INK = 1.5  # Observed luminance spread: about 1.8 for distant faint ink, up to 1.1 for blank paper


def _same_writing(reference, patch):
    """Is this the same writing, a little stretched or shifted? The outline of a board that ran
    out of the picture changes shape when the camera turns, so its words land elsewhere.
    Same board after a move 0.90 or more, other things in the room 0.52 or less."""
    # Cap strong responses so furniture inside an inaccurate outline cannot dominate the ink match.
    def soft(ink):
        """Blur the ink a little, so a small shift does not matter."""
        return cv2.GaussianBlur(cv2.min(ink, 12), (0, 0), 1)
    part = soft(reference)[24:-24, 24:110]
    best = 0.
    for sx in (.7, .8, .87, .93, 1, 1.07, 1.15, 1.25, 1.4):
        for sy in (.93, 1, 1.07):
            p = soft(cv2.resize(patch, None, fx=sx, fy=sy))
            if p.shape[1] < part.shape[1]:
                continue
            best = max(best, float(cv2.matchTemplate(p, part, cv2.TM_CCOEFF_NORMED).max()))
    return best > .7


class BoardReference:
    """Remember the board orientation independently of the camera resolution."""

    def __init__(self):
        """Nothing to compare with yet."""
        self.ink = None
        self.shape = None
        self.last_quad = None
        self.turns = 0
        self._until_check = 0
        self.same_board = False
        self.steady = 0  # Frames tracked since the current lock
        self.weak = False  # The current lock came from a low-confidence detection
        self.cut = False  # The current outline extends beyond the image boundary
        self.rival = 0  # Consecutive detections of a different candidate board

    @staticmethod
    def inspect_surface(frame, corners, strict=False):
        """Verify a paper-like background in camera light, before the
        colour detector's contrast stretch. A bright foreground contour
        can have good edges but no dominant writing surface inside it.
        strict, for a weak find: boards and paper measured 0.98 even or more, a curtain 0.67."""
        patch = warp_board(frame, corners, (144, 144))
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)[9:-9, 9:-9]
        paper = float(np.percentile(gray[::2, ::2], 75))
        plausible = paper > 28 and np.mean(gray >= 0.72 * paper) > (0.85 if strict else 0.55)
        return plausible, plausible and _ink(patch).std() > INK

    def remember(self, raw, frame_shape):
        """Keep a small picture of the writing, to recognise this board later."""
        small = cv2.resize(raw, (144, 144), interpolation=cv2.INTER_AREA)
        self.ink = _ink(small)
        self.shape = frame_shape

    @property
    def in_place(self):
        """Agreement that proves the board has not moved. Camera noise is a larger share of faint
        writing: a still board scored 0.90 to 0.92 at a spread of 1.9."""
        return .90 if self.ink is None or self.ink.std() > 3 else .84

    def evidence(self, frame, prior):
        """Return whole-board agreement and independent evidence of visible ink."""
        if (prior is None or self.shape != frame.shape[:2]
                or self.ink is None or self.ink.std() <= INK):
            return 0., False
        held = _ink(warp_board(frame, prior, (144, 144)))
        score = float(cv2.matchTemplate(held, self.ink, cv2.TM_CCOEFF_NORMED)[0, 0])
        # On a distant sheet a few sensor pixels of drift can defeat a
        # whole-board match. Allow the burst aligner to absorb this much.
        if score < .90 and quad_diagonal(prior) < 500:
            scores = cv2.matchTemplate(held, self.ink[3:-3, 3:-3], cv2.TM_CCOEFF_NORMED)
            if scores.max() > .94 and self.ink[3:-3, 3:-3].std() > INK:
                score = float(scores.max())
        if score >= self.in_place:
            return score, True
        # Agreement in two separated ink regions rejects a proposed camera move.
        # Corner coordinates come from the detector.
        seen = []
        for y in (0, 34, 68, 102):
            for x in (0, 34, 68, 102):
                ref = self.ink[y : y + 32, x : x + 32]
                if cv2.meanStdDev(ref)[1][0, 0] < 6:
                    continue
                tile = held[y:y + 32, x:x + 32]
                if cv2.matchTemplate(tile, ref, cv2.TM_CCOEFF_NORMED)[0, 0] > .88:
                    if any(max(abs(x - u), abs(y - v)) >= 68 for u, v in seen):
                        return score, True
                    seen.append((x, y))
        return score, False

    def check(self, frame, corners, prior, score):
        """Return oriented corners, evidence for a move, and evidence for a blockage."""
        self.same_board = False
        q = np.roll(corners, -self.turns, axis=0)
        if self.ink is None:
            return q, False, False
        changed = prior is None or self.shape != frame.shape[:2]
        tol = max(12., 0.015 * quad_diagonal(q))
        distance = float("inf") if changed else max_corner_distance(q, prior)
        near = distance < tol
        # Noisy edges on a small sheet can move by less than the nominal
        # tolerance yet make the tracker reject almost every frame. Prefer
        # a verified stationary image over such a corner adjustment.
        partial = False
        if not changed and distance > 1.0:
            held_score, partial = self.evidence(frame, prior)
            if held_score >= self.in_place:
                return prior, False, False
        else:
            held_score = 0.
        # A centred board can keep the same outline through a half turn.
        # Check periodically even when the corners have not moved.
        if near and self._until_check > 0:
            self._until_check -= 1
            return q, False, False
        self._until_check = 4

        # Camera roll can change the detector's top-left label abruptly.
        # One np.rot90 step maps the previous top-right corner to top-left.
        patch = _ink(warp_board(frame, corners, (144, 144)))
        matched = False
        best_score = 0.0
        if self.ink.std() > INK and patch.std() > INK:
            scores = [
                float(cv2.matchTemplate(np.rot90(patch, k), self.ink, cv2.TM_CCOEFF_NORMED)[0, 0])
                for k in range(4)
            ]
            turn = int(np.argmax(scores))
            best_score = scores[turn]
            if best_score > 0.72 and best_score - sorted(scores)[-2] > 0.12:
                matched = True
                q = np.roll(corners, -turn, axis=0)
                if not changed and max_corner_distance(q, prior) < tol:
                    self.turns = turn
                    return q, False, False

        if partial and not matched and not near:
            return prior, False, True
        if near and not matched:
            return q, False, False
        # When ink stays registered despite noisy corners on a pale wall, continue sampling
        # with the verified transform to preserve alignment.
        if (held_score > max(0.85, best_score + 0.05)
                and distance < 0.15 * quad_diagonal(prior)):
            return prior, False, False
        fixed = None if changed else np.linalg.norm(q - prior, axis=1) < tol
        if not changed and fixed.sum() >= 2 and cv2.contourArea(q) < 0.97 * cv2.contourArea(prior):
            return q, False, True
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if not changed and not matched and self.ink.std() > INK and patch.std() > INK:
            old = kernels.side_support(gray, prior, max(3., tol * 0.45), 10., 40)
            if np.count_nonzero(old > 0.48) < 2 and _same_writing(self.ink, patch):
                matched, q = True, corners
        # Replace an unproven or clipped lock after half a second of consistent detections
        # elsewhere. A weak lock becomes established after 2 s of tracking.
        if not changed and not matched and self.weak and (self.steady < 60 or self.cut):
            self.rival += 1
            if self.rival >= 15:
                return corners, True, False
        # A stationary foreground rectangle can hide the board for minutes. Require some
        # matching content before replacing a textured reference, even after a large pose change.
        # Use geometry for blank boards.
        anchor = self.last_quad if prior is None else prior
        if (not matched and anchor is not None and self.shape == frame.shape[:2] and best_score < .30
                and self.ink.std() > INK
                and max_corner_distance(q, anchor) > .15 * quad_diagonal(anchor)):
            return prior, False, True
        if matched or changed:
            self.same_board = matched
            self._until_check = 0
            return q, True, False
        # A covered edge can move in the detection while the remaining edges stay in place.
        # Treat the old pose as valid while those visible edges still agree.
        support = kernels.side_support(gray, prior, max(3., tol * 0.45), 10., 40)
        visible = np.count_nonzero(support > 0.48)
        if fixed.sum() >= 2 or visible >= 2:
            # A clipped board can expand as the presenter moves away.
            grows = cv2.contourArea(q) > 1.03 * cv2.contourArea(prior)
            return q, False, not (grows and visible < 4)
        if held_score > 0.60:
            return q, False, True
        # A blank board has no ink to match. Require all sides to move, clear
        # new edges and a broadly consistent size before trusting the new pose.
        ratio = cv2.contourArea(q) / max(1., cv2.contourArea(prior))
        plausible = score >= 0.72 and 0.4 < ratio < 2.5 and not fixed.any()
        return q, plausible, False

    def align(self, detected, held, weak=False, cut=False):
        """Commit the detector's corner order only once the move is confirmed."""
        self.last_quad = held.copy()
        self.steady = self.rival = 0
        self.weak, self.cut = weak, cut
        self.turns = int(np.argmin(np.linalg.norm(detected - held[0], axis=1)))


def writing_shift(new: np.ndarray, kept: np.ndarray, hidden: np.ndarray | None = None):
    """How `new` must be warped so that its writing lies on that of `kept` (both cleaned boards of
    one size): (3x3 matrix, largest shift in pixels, is it sure for the whole board). None if it
    lies there already, or if too little writing agrees. hidden: mask of whoever stands in front.

    The kept board is renewed cell by cell. When the outline moves by a few pixels while somebody
    is in front, letters would otherwise be cut into pieces that do not fit."""
    h, w = kept.shape[:2]
    size = 800, max(8, round(800 * h / w))
    a, b = (
        cv2.GaussianBlur(cv2.cvtColor(shrink(x, size), cv2.COLOR_BGR2GRAY), (0, 0), 1)
        for x in (kept, new)
    )
    mask = np.zeros_like(a)
    mask[8:-8, 8:-8] = 255
    if hidden is not None and hidden.any():
        small = cv2.resize(np.uint8(hidden), size, interpolation=cv2.INTER_NEAREST)
        mask[cv2.dilate(small, np.ones((25, 25), np.uint8)) > 0] = 0
    # Pick up to 200 well-defined ink features outside the foreground mask.
    points = cv2.goodFeaturesToTrack(a, 200, .05, 12, mask=mask)
    if points is None or len(points) < 12:
        return None
    # Track features in both directions. Reject matches with excessive forward-backward error.
    look = dict(winSize=(21, 21), maxLevel=2)
    end, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, **look)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, end, None, **look)
    good = (ok & valid).ravel().astype(bool) & (np.abs(points - back).max(axis=(1, 2)) < .5)
    if good.sum() < max(12, .5 * len(points)):  # Erasure or unrelated writing
        return None
    a, b = points[good, 0], end[good, 0]
    if np.percentile(np.linalg.norm(a - b, axis=1), 80) < .3:
        return None
    # Use RANSAC to reject inconsistent matches. Require spatial coverage so a cluster
    # of features in one corner cannot determine the board transform.
    spread = np.ptp(a, axis=0) / np.float32(size)
    wide = spread.min() > .5 and len(a) >= 30
    if wide:
        m, agree = cv2.findHomography(b, a, cv2.RANSAC, 1.)
    else:
        fit = cv2.estimateAffine2D if spread.min() > .2 and len(a) >= 30 else cv2.estimateAffinePartial2D
        m, agree = fit(b, a, method=cv2.RANSAC, ransacReprojThreshold=1.)
        m = None if m is None else np.vstack([m, [0, 0, 1]])
    if m is None or agree.sum() < max(10, .5 * len(a)):
        return None
    shift = float(np.linalg.norm(a - b, axis=1)[agree.ravel() > 0].max()) * w / size[0]
    up = np.diag([w / size[0], h / size[1], 1.])
    return up @ m @ np.linalg.inv(up), shift, bool(wide)


class PushedBoard:
    """Where did the board go when somebody pushed it and still hides a part of it?

    The finder needs all four sides. Small patches of the writing and the frame that are still in
    sight are looked up in the new picture instead. A board on a stand can only slide, come closer
    and turn, and a nudged camera shifts it up or down, so a few patches on one half are enough to
    place the other half too."""

    WIDTH, PATCH, REACH = 960, 14, 45

    def __init__(self):
        """anchor: the last picture in which the board was found for sure."""
        self.anchor = None
        self._last = None
        self._next = 0.

    def _small(self, frame):
        """A grey copy, 960 pixels wide, with more contrast so pale writing counts too."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(
            shrink(frame, (self.WIDTH, round(self.WIDTH * h / w))), cv2.COLOR_BGR2GRAY
        )
        return cv2.createCLAHE(3, (8, 8)).apply(cv2.GaussianBlur(gray, (0, 0), 1))

    def remember(self, frame, corners, person) -> None:
        """A picture in which the outline is sure. person: small mask of whoever stands there."""
        self.anchor = frame, corners.copy(), person
        self._last = None

    def _patches(self):
        """Choose up to 120 clear points on the board, away from the person."""
        frame, corners, person = self.anchor
        if person is None:
            person = np.zeros((8, 8), np.uint8)
        gray = self._small(frame)
        q = corners * (self.WIDTH / frame.shape[1])
        mask = np.zeros_like(gray)
        cv2.fillConvexPoly(mask, np.int32(q), 255)
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        mask[self._hidden(person, gray.shape, 2 * self.PATCH + 1)] = 0
        points = cv2.goodFeaturesToTrack(gray, 120, .005, 14, mask=mask)
        return gray, q, np.empty((0, 2), int) if points is None else np.int32(points[:, 0])

    @staticmethod
    def _hidden(person, shape, wider):
        """The area a person covers, made wider."""
        mask = cv2.resize(np.uint8(person), shape[::-1], interpolation=cv2.INTER_NEAREST)
        return cv2.dilate(mask, np.ones((wider, wider), np.uint8)) > 0

    def _match(self, before, after, points, hidden):
        """Look for each small patch in the new picture. Returns where they were and where they are
        now."""
        n, reach = self.PATCH, self.REACH
        h, w = before.shape
        a, b = [], []
        for x, y in points:
            if not (n <= x < w - n and n <= y < h - n):
                continue
            x0, y0 = max(0, x - n - reach), max(0, y - n - reach)
            score = cv2.matchTemplate(after[y0:y + n + 1 + reach, x0:x + n + 1 + reach],
                                      before[y - n:y + n + 1, x - n:x + n + 1], cv2.TM_CCOEFF_NORMED)
            _, best, _, at = cv2.minMaxLoc(score)
            if best < .75:
                continue
            cv2.circle(score, at, 6, -1, -1)
            end = x0 + at[0] + n, y0 + at[1] + n
            if best - score.max() > .05 and not hidden[end[1], end[0]]:  # Reject a match when another location scores nearly as well
                a.append((x, y))
                b.append(end)
        return np.float64(a).reshape(-1, 2), np.float64(b).reshape(-1, 2)

    def find(self, frame, person, now, K=None):
        """The new corners, once two looks agree, else None. At most three looks a second."""
        if self.anchor is None or person is None or now < self._next or self.anchor[0].shape != frame.shape:
            return None
        self._next = now + .33
        before, q, points = self._patches()
        after = self._small(frame)
        a, b = self._match(before, after, points, self._hidden(person, after.shape, 15))
        scale = frame.shape[1] / self.WIDTH
        moved = slide_and_turn(a, b, q, after.shape[::-1], None if K is None else np.diag([1 / scale, 1 / scale, 1]) @ K)
        last, self._last = self._last, moved
        if moved is None or last is None or max_corner_distance(moved, last) > 6:
            return None
        return np.float32((moved + last) / 2 * scale)


def slide_and_turn(a, b, corners, size, K=None):
    """Corners after the board slid sideways, came closer, turned about its upright axis or shifted up, from
    points on it before (a) and after (b). None if fewer than 6 of them, or 60%, agree."""
    if len(a) < 6:
        return None
    pose = board_pose(corners, size, K)
    aspect = estimate_aspect(corners, size, K=K if K is not None else camera_matrix(pose.focal, size))[0] if pose else None
    if not aspect:
        return None
    K = camera_matrix(pose.focal, size) if K is None else K
    flat = np.float64([[-aspect / 2, -.5], [aspect / 2, -.5], [aspect / 2, .5], [-aspect / 2, .5]])
    H = cv2.getPerspectiveTransform(np.float32(flat), np.float32(corners)).astype(np.float64)
    B = np.linalg.inv(K) @ H
    B /= np.sign(B[2, 2]) * (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1])) / 2
    out = np.cross(B[:, 0], B[:, 1])

    def seen(move, p):
        """Points p of the board in the picture after (sideways, closer, turn, down)."""
        c, s = np.cos(move[2]), np.sin(move[2])
        x = (
            np.outer(p[:, 0] * c + move[0], B[:, 0])
            + np.outer(p[:, 1] + move[3], B[:, 1])
            + np.outer(p[:, 0] * s + move[1], out)
            + B[:, 2]
        ) @ K.T
        return x[:, :2] / x[:, 2:]

    def solve(use, move=(0., 0., 0., 0.)):
        """Improve the four movement numbers step by step until the points fit (Gauss-Newton)."""
        move = np.float64(move)
        for _ in range(5):
            at = seen(move, plane[use])
            slope = np.stack([(seen(move + d, plane[use]) - at).ravel() / 1e-4 for d in np.eye(4) * 1e-4], 1)
            move = move + np.linalg.solve(slope.T @ slope + np.eye(4) * 1e-6, slope.T @ (b[use] - at).ravel())
            if np.abs(move).max() > .6:
                return None
        return move

    plane = cv2.perspectiveTransform(a[None], np.linalg.inv(H))[0]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(40):
        move = solve(rng.choice(len(a), 2, replace=False))
        if move is not None:
            good = np.linalg.norm(seen(move, plane) - b, axis=1) < 2.5
            if best is None or good.sum() > best[1].sum():
                best = move, good
    if best is None or best[1].sum() < max(6, .6 * len(a)):
        return None
    move = solve(np.flatnonzero(best[1]), best[0])
    return None if move is None else np.float32(seen(move, flat))
