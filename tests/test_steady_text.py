"""Existing text stays complete when the outline moves slightly while a person is in front."""

import cv2
import numpy as np
import pytest

from calypso.enhance import _frame_marks
from calypso.occlusion import StableBoard
from calypso.registration import writing_shift

W, H = 1600, 1120
SHIFTS = {
    "slide": [(9, 5)] * 4,
    "one corner": [(0, 0), (0, 0), (0, 0), (-14, 6)],
    "closer": [(-8, -6), (8, -6), (8, 6), (-8, 6)],
}


def _page(size=2.2, rows=8, pen=(150, 90, 50), width=5):
    page = np.full((H, W, 3), 250, np.uint8)
    for i in range(rows):
        for x in range(70 + 25 * (i % 3), W - 200, round(250 * size)):
            cv2.putText(
                page, f"word {i}", (x, 130 + i * 900 // rows), 2, size, pen, width, cv2.LINE_AA
            )
    return page


def _shifted(page, name):
    box = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    m = cv2.getPerspectiveTransform(box, box + np.float32(SHIFTS[name]))
    return cv2.warpPerspective(page, m, (W, H), borderMode=cv2.BORDER_REPLICATE), m


def _person(share):
    mask = np.zeros((H, W), bool)
    mask[:, : round(share * W)] = True
    return mask


@pytest.mark.parametrize("name", SHIFTS)
@pytest.mark.parametrize("share", [0, 0.3, 0.55])
@pytest.mark.parametrize(
    "look", [dict(), dict(size=1.1, rows=14, width=2), dict(pen=(130, 130, 130), width=3)]
)
def test_new_picture_is_laid_on_the_old_writing(name, share, look):
    kept = _page(**look)
    new, true = _shifted(kept, name)
    noise = np.random.default_rng(0).normal(0, 5, new.shape)
    new = np.uint8(np.clip(new * 0.93 + noise, 0, 255))
    person = _person(share)
    new[person] = (90, 110, 120)
    matrix, far, _ = writing_shift(new, kept, person)
    seen = np.float32(
        [
            [[x, y]]
            for x in range(round((share + 0.1) * W), W - 60, 90)
            for y in range(100, H - 150, 90)
        ]
    )
    back = cv2.perspectiveTransform(cv2.perspectiveTransform(seen, true), matrix)
    off = np.linalg.norm(back - seen, axis=2)
    assert (
        np.median(off) < 1.1 and off.max() < 3.5
    )  # Largest error occurs in the blank area of the 1600 px board
    assert far > 2


def test_nothing_moves_without_a_reason():
    page, blank = _page(), np.full((H, W, 3), 250, np.uint8)
    assert writing_shift(page, page, None) is None
    assert writing_shift(blank, blank, None) is None
    assert writing_shift(_page(rows=0), page, None) is None  # Erase all writing
    other = cv2.rotate(page, cv2.ROTATE_180)
    assert writing_shift(other, page, None) is None  # Add different writing
    more = page.copy()
    cv2.putText(more, "NEW", (900, 1060), 2, 3, (40, 40, 200), 9)
    assert writing_shift(more, page, None) is None


def test_kept_board_moves_in_one_piece():
    page = _page()
    stable = StableBoard()
    stable.update(page, page, 0.0)
    new, m = _shifted(page, "one corner")
    stable.move(m)
    assert cv2.absdiff(stable.board, new).mean() < 0.5
    assert stable.board_raw.shape == (H // 4, W // 4)


def test_letters_that_touch_the_frame_stay():
    letters = np.zeros((574, 820), np.uint8)
    cv2.putText(letters, "So", (400, 23), 0, 0.8, 255, 2)
    density = np.float32(letters) * 0.2 / 255
    density[:4, 200:600] = 0.3  # Simulate the board frame
    density[300:420, 814:] = 0.3
    marks = _frame_marks(density)
    assert marks[:4, 210:590].mean() > 0.95 and marks[310:410, 814:].all()
    assert marks[8:24, 400:432][density[8:24, 400:432] > 0.1].mean() < 0.1


def test_board_only_follows_an_outline_that_stays_corrected():
    from calypso.pipeline import Pipeline
    from calypso.settings import load

    p = Pipeline(load("vr"))
    off = np.float64([[1, 0, 30], [0, 1, 4], [0, 0, 1]]), 30.0, True
    back = np.float64([[1, 0, -30], [0, 1, -4], [0, 0, 1]]), 30.0, True
    small = np.float64([[1, 0, 2], [0, 1, 0], [0, 0, 1]]), 2.0, True
    unsure = off[0], 30.0, False

    def seen(*shifts, alone=False):
        p._off = None
        return [p._lasting(s, (W, H), alone) for s in shifts]

    n = p.LASTING
    assert not any(seen(*[off] * (n - 1), None, *[off] * (n - 1)))  # Simulate two person crossings
    assert not any(seen(*[off, back] * n))
    assert not any(seen(*[small] * 3 * n)) and not any(seen(*[unsure] * 3 * n))
    assert seen(*[off] * n) == [False] * (n - 1) + [True]
    assert seen(*[unsure] * n, alone=True)[
        -1
    ]  # A few visible words suffice when the person mask is empty
