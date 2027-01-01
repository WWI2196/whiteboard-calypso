"""Ghost outline: the fast version (person's bounding box, OpenCV blend) matches the
original full-board float version."""
import time

import cv2
import numpy as np

from calypso.occlusion import ghost_overlay


def reference_ghost(clean, raw, mask, strength=0.25, outline=(40, 140, 255)):
    """The original implementation (whole board, NumPy float32)."""
    if mask is None or not mask.any():
        return clean
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3)[..., None] * strength
    out = (clean.astype(np.float32) * (1 - m) + raw.astype(np.float32) * m).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = [c for c in contours if cv2.contourArea(c) > 0.002 * mask.size]
    cv2.drawContours(out, big, -1, outline, 2, cv2.LINE_AA)
    return out


def scene():
    rng = np.random.default_rng(3)
    clean = np.full((1200, 1600, 3), 250, np.uint8)
    cv2.putText(clean, "x^2 + y^2", (100, 300), cv2.FONT_HERSHEY_SIMPLEX, 4, (20, 20, 20), 8)
    raw = rng.integers(0, 255, clean.shape, dtype=np.uint8)
    mask = np.zeros(clean.shape[:2], bool)
    cv2.ellipse(mask.view(np.uint8), (700, 900), (220, 420), 0, 0, 360, 1, -1)
    return clean, raw, mask


def test_fast_ghost_matches_reference():
    clean, raw, mask = scene()
    fast, ref = ghost_overlay(clean, raw, mask), reference_ghost(clean, raw, mask)
    diff = np.abs(fast.astype(int) - ref)
    assert diff.max() <= 2 and diff.mean() < 0.05


def test_ghost_does_not_touch_its_input_or_far_pixels():
    clean, raw, mask = scene()
    before = clean.copy()
    out = ghost_overlay(clean, raw, mask)
    assert np.array_equal(clean, before)               # The saved board retains the original pixels
    assert np.array_equal(out[:, 1200:], clean[:, 1200:])
    assert ghost_overlay(clean, raw, np.zeros_like(mask)) is clean


def test_ghost_mask_at_the_border():
    clean, raw, _ = scene()
    mask = np.zeros(clean.shape[:2], bool)
    mask[1000:, :300] = True                           # The presenter is partially outside the board
    diff = np.abs(ghost_overlay(clean, raw, mask).astype(int) - reference_ghost(clean, raw, mask))
    assert diff.max() <= 2


def test_fast_ghost_is_faster():
    clean, raw, mask = scene()
    def t(fn):
        fn(clean, raw, mask)
        s = time.perf_counter()
        for _ in range(10):
            fn(clean, raw, mask)
        return time.perf_counter() - s
    assert t(ghost_overlay) < 0.6 * t(reference_ghost)


def test_ghost_outline_is_smooth_not_stepped():
    """Found live: the outline round a finger had 4-px steps (the silhouette is measured at a
    quarter of the board size). A smooth outline is about as long as the true one."""
    from calypso.occlusion import StableBoard
    sb = StableBoard()
    small = np.zeros((282, 400), np.uint8)
    cv2.circle(small, (200, 141), 60, 1, -1)
    sb.person_small = small
    m = sb.person_mask((1600, 1128)).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    assert cv2.arcLength(contours[0], True) < 1.08 * 2 * np.pi * 240


def test_ghost_ignores_a_still_change_on_the_board():
    """Found live: a patch that changed but doesn't move (lighting, exposure) was outlined as
    blocky grid cells. Only moving people get a ghost; the patch is still held back."""
    from calypso.occlusion import StableBoard
    sb = StableBoard()
    board = np.full((1128, 1600, 3), 230, np.uint8)
    lit = board.copy()
    lit[300:700, 500:1100] = 175                         # one still, darker patch
    t = 0.0
    for _ in range(12):
        sb.update(board, board, now=t)
        t += 0.125
    for _ in range(12):
        kept = sb.update(lit, lit, now=t)
        t += 0.125
    assert sb.person_mask((1600, 1128)) is None
    assert kept[500, 800].mean() > 220                   # The stationary-object hold is still active (3 s)


def test_a_brightness_change_plus_a_moving_hand_is_not_a_whole_board_person():
    """Found live: the camera's exposure changed and stayed, then a hand moved. The whole
    board differed from the kept copy and touched the motion, so all of it became the
    'person': viewers saw the board tinted and outlined."""
    from calypso.occlusion import StableBoard
    sb = StableBoard()
    board = np.full((1128, 1600, 3), 225, np.uint8)
    cv2.putText(board, "x^2 + y^2", (200, 600), cv2.FONT_HERSHEY_SIMPLEX, 5, (40, 40, 40), 12)
    t = 0.0
    for k in range(40):
        frame = board if k < 12 else cv2.convertScaleAbs(board, alpha=0.8)
        if k >= 12:
            frame = frame.copy()
            cv2.circle(frame, (1300 + 15 * (k % 6), 900), 90, (90, 110, 140), -1)    # a moving hand
        sb.update(frame, frame, now=t)
        t += 0.125
    m = sb.person_mask((1600, 1128))
    assert m is not None and m.mean() < 0.05            # The mask follows the moving hand


def test_a_moving_shadow_is_not_a_person():
    """Found live: someone moving beside the sheet cast a soft shadow across it (a lamp
    nearby). The darker area touched motion, so up to 30% of the board was tinted and
    outlined as a 'person' with nobody on the board."""
    from calypso.occlusion import StableBoard
    board = np.full((1128, 1600, 3), 225, np.uint8)
    cv2.putText(board, "x^2 + y^2", (200, 600), cv2.FONT_HERSHEY_SIMPLEX, 5, (40, 40, 40), 12)
    xx = np.arange(1600, dtype=np.float32)
    for depth, soft in ((0.25, 150), (0.35, 250)):
        sb, t, worst = StableBoard(), 0.0, 0.0
        for k in range(48):
            edge = -400 + 25 * max(0, k - 12)                       # sweeps in from the left
            shade = 1 - depth / (1 + np.exp((xx - edge) / soft * 4))
            frame = np.clip(board * shade[None, :, None], 0, 255).astype(np.uint8)
            sb.update(frame, frame, now=t)
            t += 0.125
            m = sb.person_mask((1600, 1128))
            worst = max(worst, 0.0 if m is None else m.mean())
        assert worst < 0.01, (depth, soft, worst)
