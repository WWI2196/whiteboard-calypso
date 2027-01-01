"""Partly erased whiteboards: residue is removed and faint red ink keeps its colour."""

import cv2
import numpy as np
import pytest

from calypso.enhance import Cleaner

SIZE = (412, 264)
RED, BLACK = (0.075, 0.075, 0.025), (0.075, 0.075, 0.075)  # light absorbed per channel (BGR)


def _dirty_board(scale, words=(), seed=0):
    """Render a blue-grey board with up to 3% dark residue and a thin pen at 7.5%."""
    rng = np.random.default_rng(seed)
    w, h = round(SIZE[0] * scale), round(SIZE[1] * scale)
    residue = cv2.GaussianBlur(rng.normal(0, 1, SIZE[::-1]), (0, 0), 1.8)
    residue = np.clip(residue / residue.std(), 0, 3) * 0.008
    residue *= np.linspace(0.4, 1.2, SIZE[0])  # one side is dirtier
    residue = cv2.resize(residue, (w, h), interpolation=cv2.INTER_CUBIC)[:, :, None]
    board = np.float32((186, 172, 165)) * (1 - residue)
    masks = []
    for text, y, absorbed in words:
        ink = np.zeros((h, w), np.uint8)
        cv2.putText(
            ink,
            text,
            (round(60 * scale), round(y * scale)),
            0,
            1.0 * scale,
            255,
            max(1, round(2 * scale)),
            cv2.LINE_AA,
        )
        board *= 1 - ink[:, :, None] / 255 * np.float32(absorbed)
        masks.append(ink > 200)
    board = cv2.GaussianBlur(board, (0, 0), 0.6 * scale) + rng.normal(0, 0.5, board.shape)
    return np.clip(board, 0, 255).astype(np.uint8), masks


def _scan(board, scale):
    cleaner = Cleaner("scan")
    return cleaner.scan_small(board, SIZE) if scale == 1 else cleaner(board)


@pytest.mark.parametrize("scale", [1, 3])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_eraser_residue_is_not_writing(scale, seed):
    board, _ = _dirty_board(scale, seed=seed)
    assert (_scan(board, scale).min(axis=2) < 200).mean() < 0.002


@pytest.mark.parametrize("scale", [1, 3])
def test_faint_words_keep_their_strokes_and_colour_on_a_dirty_board(scale):
    board, (black, red) = _dirty_board(scale, [("Maharagama", 80, BLACK), ("Computer", 160, RED)])
    out = _scan(board, scale).astype(int)
    dark = out.min(axis=2) < 200
    assert dark[black].mean() > 0.9 and dark[red].mean() > 0.9
    near = cv2.dilate(np.uint8(black | red), np.ones((9 * scale,) * 2, np.uint8)) > 0
    assert dark[~near].mean() < 0.002
    b, g, r = np.median(out[red], axis=0)
    assert r > max(b, g) + 70
    assert np.ptp(np.median(out[black], axis=0)) < 25


def test_thin_black_pen_under_a_warm_lamp_does_not_turn_brown():
    """Webcam compression keeps brightness sharp and blurs colour."""
    ink = np.zeros(SIZE[::-1], np.uint8)
    cv2.putText(ink, "Hello from here", (50, 140), 0, 0.9, 255, 1, cv2.LINE_AA)
    board = (
        np.float32((104, 123, 150)) - 7 / 255 * ink[:, :, None]
    )  # Use an equal intensity drop in each colour channel
    board += np.random.default_rng(0).normal(0, 0.4, board.shape)
    out = Cleaner("scan").scan_small(np.float32(board), SIZE)
    assert (out.min(axis=2)[ink > 200] < 200).mean() > 0.8
    assert np.ptp(np.median(out[ink > 200], axis=0)) < 25
