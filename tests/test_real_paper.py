"""A white sheet on a beige wall: problems seen with a real camera, rebuilt as synthetic scenes."""
import cv2
import numpy as np

from calypso.detect import find_board_edges
from calypso.enhance import Cleaner
from calypso.track import Tracker
from scenes import QUAD_30, corner_error

SHEET = np.float32([[820, 725], [1125, 718], [1139, 926], [812, 930]])   # 3% of the frame, as measured


def _beige_wall_with_white_sheet(seed=0):
    """Warm light: the beige wall is as bright in grey as the white sheet, only more coloured."""
    rng = np.random.default_rng(seed)
    frame = np.empty((1080, 1920, 3), np.float32)
    frame[:] = (92, 134, 171)                                        # wall, grey ~140
    sheet = np.zeros((1080, 1920), np.uint8)
    cv2.fillPoly(sheet, [SHEET.astype(np.int32)], 255)
    frame[sheet > 0] = (128, 136, 152)                               # sheet, grey ~140, low chroma
    frame = cv2.GaussianBlur(frame, (0, 0), 2.0) + rng.normal(0, 3, frame.shape)
    return np.clip(frame, 0, 255).astype(np.uint8)


def test_white_sheet_on_a_wall_of_the_same_grey_is_found():
    f = _beige_wall_with_white_sheet()
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    assert find_board_edges(gray)[0] is None                         # Sheet and wall match in luminance
    q, _ = find_board_edges(f)
    assert q is not None and corner_error(q, SHEET) < 6


def test_small_refinements_do_not_start_a_new_lock():
    """Jitter of a few px used to relock every 5 frames (33 locks in 15 s), wiping the kept board."""
    rng = np.random.default_rng(0)
    t = Tracker()
    for _ in range(Tracker.ACQUIRE):
        t.update(np.float32(QUAD_30))
    for _ in range(150):
        t.update(np.float32(QUAD_30) + rng.normal(0, 4, (4, 2)).astype(np.float32))
    assert t.locks == 1 and corner_error(t.corners, QUAD_30) < 6      # input noise: 4 px std


def _faint_board(contrast=14, seed=0):
    rng = np.random.default_rng(seed)
    b = np.full((520, 800, 3), 200, np.float32)
    ink = np.zeros((520, 800), np.uint8)
    for i, word in enumerate(("hello", "this is a", "test paper")):
        cv2.putText(ink, word, (60, 140 + 130 * i), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 3, cv2.LINE_AA)
    b -= (ink[..., None] / 255.0) * contrast
    b += rng.normal(0, 2, b.shape)
    return np.clip(b, 0, 255).astype(np.uint8), ink > 128


def test_faint_style_keeps_pencil_writing_and_a_white_board():
    board, ink = _faint_board()
    dark = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 160
    faint, colour = dark(Cleaner("faint")(board)), dark(Cleaner("colour")(board))
    assert faint[ink].mean() > 0.6 > colour[ink].mean()             # Retain most stroke pixels
    assert faint[~ink].mean() < 0.01                                 # Preserve a white background
    blank = np.clip(200 + np.random.default_rng(1).normal(0, 2, board.shape), 0, 255).astype(np.uint8)
    assert dark(Cleaner("faint")(blank)).mean() < 0.002              # A blank board contains no isolated marks


def _lamp_pool_around_a_bluish_sheet(seed=0):
    """Found live: a lamp lit the wall around the sheet to near-white, as bright and as pale as
    the paper. Only the tint differs: the camera's white balance made the paper bluish."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:1080, 0:1920].astype(np.float32)
    c = SHEET.mean(axis=0)
    pool = np.exp(-((xx - c[0]) ** 2 + (yy - c[1] - 120) ** 2) / (2 * 420.0 ** 2))[..., None]
    wall = np.float32((70, 105, 135)) * (1 - pool) + np.float32((205, 218, 228)) * pool
    sheet = np.zeros((1080, 1920), np.uint8)
    cv2.fillPoly(sheet, [SHEET.astype(np.int32)], 255)
    frame = np.where(sheet[..., None] > 0, np.float32((228, 214, 205)), wall)   # Same luminance with a blue tint
    frame = cv2.GaussianBlur(frame, (0, 0), 2.0) + rng.normal(0, 3, frame.shape)
    return np.clip(frame, 0, 255).astype(np.uint8)


def test_sheet_inside_a_pool_of_lamplight_is_found_not_the_pool():
    for seed in range(3):
        q, _ = find_board_edges(_lamp_pool_around_a_bluish_sheet(seed), aspect=29.7 / 21)
        assert q is not None and corner_error(q, SHEET) < 6


def test_wall_at_the_board_edge_is_not_shown_as_writing():
    """Found live: corners a few px outside the sheet let a strip of wall into the board
    image, and the cleaner drew it as a coloured line round the edge."""
    from calypso.pipeline import Pipeline
    from scenes import load_strong as load
    from scenes import render
    sc = render(QUAD_30, markers=False, glare=False, seed=2)
    c = np.float32(sc.corners)
    wide = c + 4 * np.sign(c - c.mean(axis=0))                      # 4 px outside each corner
    pipe = Pipeline(load("classroom").validate())
    pipe.set_corners(wide)
    b = pipe.process(sc.frame, now=0.0).board_clean
    m = round(0.01 * max(b.shape[:2]))
    edge = np.ones(b.shape[:2], bool)
    edge[m:-m, m:-m] = False
    ink = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) < 200
    assert ink[edge].mean() < 0.01
