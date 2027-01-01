"""Live behaviour with a person: overlay, new writing, furniture and focal length estimation."""

import cv2
import numpy as np
import pytest

from calypso.calibrate import BoardLens
from calypso.detect import Detection
from calypso.enhance import Cleaner, front_objects, native_size
from calypso.geometry import camera_matrix
from calypso.pipeline import Pipeline, SameView
from calypso.settings import load


def _views(focal, n=8, noise=0.5, aspect=1.4, seed=0):
    rng = np.random.default_rng(seed)
    K = camera_matrix(focal, (1920, 1080))
    board = np.float32([[-aspect, -1, 0], [aspect, -1, 0], [aspect, 1, 0], [-aspect, 1, 0]])
    for _ in range(n):
        turn = np.radians(rng.uniform((-20, -50, -4), (20, 50, 4)))
        at = np.array(
            [rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 0.3), rng.uniform(4.5, 7) * focal / 1500]
        )
        q = cv2.projectPoints(board, turn, at, K, None)[0].reshape(4, 2)
        yield q + rng.normal(0, noise, (4, 2))


@pytest.mark.parametrize("focal", [1100, 1500, 2200])
def test_lens_is_measured_from_the_board(focal):
    lens = BoardLens()
    done = [lens.add(q, (1920, 1080)) for q in _views(focal, 12)]
    assert any(done)
    assert abs(lens.K[0, 0] / focal - 1) < 0.06


def test_one_position_never_calibrates():
    lens = BoardLens()
    q = next(_views(1500))
    rng = np.random.default_rng(1)
    assert not any(lens.add(q + rng.normal(0, 1, (4, 2)), (1920, 1080)) for _ in range(60))


def _scene():
    rng = np.random.default_rng(4)
    frame = np.full((720, 1280, 3), 120, np.uint8)
    for x, y in rng.integers((0, 0), (1200, 640), (60, 2)):  # Textured room background
        cv2.rectangle(
            frame,
            (int(x), int(y)),
            (int(x) + 60, int(y) + 50),
            rng.integers(40, 170, 3).tolist(),
            -1,
        )
    q = np.float32([[300, 150], [980, 150], [980, 600], [300, 600]])
    cv2.fillConvexPoly(frame, np.int32(q), (225, 225, 225))
    for i, text in enumerate(("Stereo vision", "homography", "camera")):
        cv2.putText(frame, text, (420, 260 + 90 * i), 0, 1.5, (60, 50, 40), 4, cv2.LINE_AA)
    return frame, q


def _person(frame):
    out = frame.copy()
    cv2.rectangle(out, (820, 90), (1060, 720), (70, 90, 60), -1)  # hides the whole right side
    return out


def test_board_stays_live_while_a_side_is_covered():
    frame, q = _scene()
    p = Pipeline(load("no-markers"))
    for i in range(12):
        r = p.process(frame, i / 8)
    assert r.status == "tracking"
    covered = _person(frame)
    for i in range(12, 24):
        r = p.process(covered, i / 8)
    assert (
        r.status == "tracking"
        and r.person is not None
        and "showing last clear board" not in r.warnings
    )
    # Add a stroke where the board is visible during side occlusion.
    cv2.putText(covered, "NEW", (330, 560), 0, 1.5, (60, 50, 40), 4, cv2.LINE_AA)
    before = p.stable.board.copy()
    for i in range(24, 40):
        r = p.process(covered, i / 8)
    h, w = before.shape[:2]
    part = np.s_[int(0.8 * h) : int(0.93 * h), int(0.04 * w) : int(0.2 * w)]
    assert before[part].min() > 200 and p.stable.board[part].min() < 120
    assert p.tracker.locks == 1


def test_same_view_sees_a_person_but_not_a_move():
    frame, q = _scene()
    view = SameView()
    view.remember(frame)
    assert view.same(_person(frame), q)
    assert not view.same(
        np.roll(frame, 12, axis=1), q
    )  # Camera motion changes both the room and board
    pushed = frame.copy()
    pushed[150:600, 312:992] = frame[
        150:600, 300:980
    ]  # Translate the board inside a stationary room
    assert not view.same(pushed, q)


def _crowd(frame):
    """Cover two thirds of the frame with a person close to the camera."""
    out = frame.copy()
    out[:, 420:] = (70, 90, 60)
    return out


class _KnownPeople:
    """Replacement for the person model that detects the colour used by _crowd."""

    def board_mask(self, frame, corners, size):
        self.last = (frame == (70, 90, 60)).all(axis=2)
        M = cv2.getPerspectiveTransform(
            np.float32(corners), np.float32([[0, 0], [size[0], 0], size, [0, size[1]]])
        )
        return cv2.warpPerspective(np.uint8(self.last), M, size) > 0

    def board_matte(self, frame_size, corners, size):
        return np.zeros(size[::-1], np.float32)

    def close(self):
        pass


def test_board_uncovered_by_the_writer_has_not_moved():
    # The initial reference includes a person. Their departure reveals previously unseen writing.
    frame, q = _scene()
    view = SameView()
    seen = _crowd(frame)
    people = view.tiles((seen == (70, 90, 60)).all(axis=2))
    view.remember(seen, people)
    nobody = np.zeros_like(people)
    assert view.same(frame, q, nobody)
    assert not view.same(np.roll(frame, 12, axis=1), q, nobody)


def test_frame_of_the_board_tells_new_writing_from_a_push():
    frame, q = _scene()
    cv2.polylines(frame, [np.int32(q)], True, (60, 60, 60), 6)
    rewritten = frame.copy()
    cv2.rectangle(rewritten, (330, 180), (950, 570), (225, 225, 225), -1)
    for y in range(230, 570, 50):
        cv2.putText(
            rewritten, "all of it is new now", (350, y), 0, 1.4, (60, 50, 40), 4, cv2.LINE_AA
        )
    pushed = frame.copy()
    pushed[140:610, 306:996] = frame[140:610, 294:984]
    view = SameView()
    nobody = view.tiles(np.zeros(frame.shape[:2], bool))
    for seen, same in ((rewritten, True), (pushed, False)):
        view.remember(frame, nobody)
        assert view.same(seen, q, nobody) == same


def test_hold_ends_while_somebody_still_stands_in_front():
    # Reproduce a recording in which the hold lasted 215 s. The system had no foreground
    # location to confirm that the board was stationary.
    import time

    frame, _ = _scene()
    p = Pipeline(load("no-markers"))
    p.segmenter = _KnownPeople()
    end = time.monotonic() + 5
    while time.monotonic() < end and not (p._steady and p.stable.board is not None):
        p.process(frame)
    assert p._steady
    p.finder.find = lambda *a, **k: None
    p.tracker.hold_frames = 15
    p._mask = None
    covered = _crowd(frame)
    started = time.monotonic()
    while time.monotonic() < started + 20:  # Slow computers need more time to confirm the board
        r = p.process(covered)
        if time.monotonic() > started + 2 and r.status == "tracking":
            break
        time.sleep(0.02)
    p.close()
    assert r.status == "tracking" and "showing last clear board" not in r.warnings


def test_another_shape_is_not_a_pushed_board_while_somebody_covers_it():
    p, frame = _locked_room()
    prior = p.tracker.corners.copy()
    p._proven, p._view.room = True, True
    p._view.same, p._covered = lambda *a: False, lambda *a: True
    cut, pushed = prior.copy(), prior + 40
    cut[3] += (230, -45)  # The person covers the lower-left corner
    for corners, accepted in ((cut, False), (pushed, True)):
        found, relocated, obstructed, _ = p._keep_outline(
            frame, Detection(corners, "edges", score=0.9), prior, corners, True, False, False
        )
        assert relocated == accepted and obstructed != accepted
        assert np.array_equal(found, corners if accepted else prior)


def _page():
    page = np.full((1000, 1400, 3), 225, np.uint8)
    for y in (200, 330, 460):
        cv2.putText(page, "Stereo vision camera", (200, y), 0, 2.2, (60, 50, 40), 6, cv2.LINE_AA)
    return page


def test_chair_and_specks_are_left_out_but_dots_stay():
    page = _page()
    clean = Cleaner("scan")(page)
    cv2.circle(page, (700, 760), 4, (60, 50, 40), -1)  # Isolated dirt
    cv2.circle(page, (866, 458), 6, (60, 50, 40), -1)  # Punctuation beside writing
    page[640:, 1000:1150] = (30, 60, 110)  # Foreground chair
    cleaner = Cleaner("scan")
    out = cleaner(page)
    assert cleaner.objects is not None and cleaner.objects[900, 1075]
    assert out[640:, 960:1190].min() > 200 and out[740:780, 680:720].min() > 200
    assert out[450:466, 858:874].min() < 120
    assert abs(float(out[150:480, 200:950].mean()) - float(clean[150:480, 200:950].mean())) < 3
    assert front_objects(clean, _page()) == (None, None)


def test_half_coloured_word_gets_one_colour():
    page = np.full((1000, 1400, 3), 225, np.uint8)
    cv2.putText(page, "Vision", (200, 330), 0, 3, (120, 115, 205), 8, cv2.LINE_AA)
    cv2.putText(page, "Vi", (200, 330), 0, 3, (150, 148, 188), 8, cv2.LINE_AA)
    out = np.int32(Cleaner("scan")(page))
    ink = out.min(axis=2) < 140
    red = out[..., 2] - out[..., :2].max(axis=2) > 25
    assert ink.sum() > 2000 and (red & ink).sum() > 0.9 * ink.sum()


def test_live_cleaning_runs_beside_the_video_and_closes():
    import time

    frame, _ = _scene()
    p = Pipeline(load("no-markers"))
    end = time.monotonic() + 6
    while time.monotonic() < end and (p._job is None):
        r = p.process(frame)
    assert p._job is not None and r.board_view is not None
    p.close()
    assert p._job is None


PENS = {"red": (60, 60, 200), "blue": (190, 90, 50), "black": (60, 60, 60)}


def _written(level=210.0):
    """Return a board with three pens, a filled drawing and the brightness `level`."""
    board = np.full((640, 960, 3), 255, np.uint8)
    for i, colour in enumerate(PENS.values()):
        cv2.putText(board, "Vision test", (80, 150 + 130 * i), 0, 2.2, colour, 5, cv2.LINE_AA)
    cv2.rectangle(board, (700, 420), (860, 560), PENS["blue"], -1)
    noise = np.random.default_rng(3).normal(0, 1.5, board.shape)
    return board, np.uint8(np.clip(board / 255.0 * level + noise, 0, 255))


def test_natural_look_keeps_pen_colours_and_adds_nothing():
    ideal, seen = _written()
    out = Cleaner("natural")(seen)
    bare = cv2.erode(ideal, np.ones((9, 9), np.uint8)).min(axis=2) == 255
    assert out[bare].min() > 215  # no dots, no lines
    for name, pen in PENS.items():
        b, g, r = out[(ideal == pen).all(axis=2)].mean(axis=0)
        assert max(b, g, r) < 215
        assert {
            "red": r - max(b, g) > 50,
            "blue": b - max(g, r) > 50,
            "black": max(b, g, r) - min(b, g, r) < 12,
        }[name], (name, b, g, r)


def test_natural_look_evens_out_a_shadow_and_a_reflection_with_writing_in_them():
    light = np.full((640, 960, 1), 200, np.float32)
    light[:, 300:520] = 135  # Person shadow
    light[90:260, 560:760] = 245  # Lamp reflection
    ideal, seen = _written(cv2.GaussianBlur(light, (0, 0), 12)[:, :, None])
    out = Cleaner("natural")(seen)
    bare = cv2.erode(ideal, np.ones((15, 15), np.uint8)).min(axis=2) == 255
    paper = np.median(out[bare])
    assert (np.abs(out[bare].mean(axis=1) - paper) > 14).mean() < 0.01
    ink = (ideal == PENS["black"]).all(axis=2)
    ink[:, :300] = ink[:, 520:] = False
    assert ink.sum() > 500 and out[ink].mean() < paper - 90


@pytest.mark.parametrize("level", [235, 100, 45])
def test_natural_look_adapts_to_a_bright_and_a_dark_room(level):
    ink = np.zeros((640, 1000), np.uint8)
    cv2.putText(ink, "Clear", (80, 200), 0, 3, 255, 5, cv2.LINE_AA)
    faint = np.zeros_like(ink)
    cv2.putText(faint, "Faint", (520, 200), 0, 3, 255, 5, cv2.LINE_AA)
    soft = [cv2.GaussianBlur(np.float32(m) / 255, (0, 0), 1.3) for m in (ink, faint)]
    seen = level * (1 - 0.45 * soft[0] - 0.07 * soft[1])
    seen = seen + np.random.default_rng(4).normal(0, 1.8, seen.shape)
    out = Cleaner("natural")(np.uint8(np.clip(seen + 0.5, 0, 255))[:, :, None].repeat(3, 2))[
        :, :, 0
    ]
    bare = cv2.dilate(cv2.max(ink, faint), np.ones((25, 25), np.uint8)) == 0
    assert np.percentile(out[bare], 0.5) > 225  # Sensor noise does not produce isolated marks
    assert out[ink > 250].mean() < 160
    if level > 200:
        assert out[faint > 250].mean() < 236  # Retain faint ink where it is distinguishable


def test_the_outline_of_a_person_does_not_linger_as_grey_lines():
    p = Pipeline(load("vr"))
    clean = np.full((400, 640, 3), 250, np.uint8)
    p.stable.board = clean.copy()
    person = np.zeros((400, 640), bool)
    person[100:, 200:300] = True
    seen = clean.copy()
    seen[90:, 195:305] = 240  # Soft boundary extends beyond the mask
    p._steady_ink(seen, person)
    assert (p._steady_ink(clean.copy()) == 250).all()


def test_the_shadow_of_an_arm_is_not_ink():
    light = np.full((640, 960), 200, np.float32)
    cv2.line(light, (330, 640), (410, 250), 145, 34)  # Narrow, soft shadow beside the person
    ideal, seen = _written(cv2.GaussianBlur(light, (0, 0), 7)[:, :, None])
    person = np.zeros(light.shape, bool)
    person[300:, :60] = True
    out = Cleaner("natural")(seen, exclude=person)
    look = np.zeros_like(person)
    look[260:, 310:460] = True
    bare = look & (cv2.erode(ideal, np.ones((15, 15), np.uint8)).min(axis=2) == 255)
    assert np.percentile(out[bare].min(axis=1), 2) > 215
    assert out[(ideal == PENS["black"]).all(axis=2) & look].mean() < 130


def test_a_board_full_of_writing_is_not_taken_for_a_noisy_one():
    ink = np.zeros((640, 1000), np.uint8)
    for y in range(40, 630, 30):
        cv2.putText(
            ink,
            "The quick brown fox jumps over lazy dogs 0123456789 matrix",
            (15, y),
            0,
            0.9,
            255,
            3,
            cv2.LINE_AA,
        )
    seen = np.uint8(200 * (1 - 0.45 * cv2.GaussianBlur(np.float32(ink) / 255, (0, 0), 1)))
    assert Cleaner("natural")(cv2.merge([seen] * 3))[ink > 250].mean() < 110


def test_a_burnt_out_lamp_spot_leaves_no_ring():
    seen = np.full((640, 1000, 3), 165, np.float32)
    cv2.ellipse(seen, (700, 200), (60, 25), 35, 0, 360, (400, 400, 400), -1, cv2.LINE_AA)
    seen = np.uint8(np.clip(cv2.GaussianBlur(seen, (0, 0), 1.5), 0, 255))
    assert Cleaner("natural")(seen).min() > 240


def test_a_board_seen_at_60_percent_is_averaged_over_several_frames():
    corners, size = np.float32([[0, 0], [700, 0], [700, 610], [0, 610]]), (1600, 1016)
    assert native_size(corners, size) is None
    assert native_size(corners, size, 0.9) == (961, 610)
    p, _ = _locked_room()
    assert p.sharp.frames


def _locked_room():
    frame, _ = _scene()
    p = Pipeline(load("no-markers"))
    for i in range(12):
        r = p.process(frame, i / 8)
    assert r.status == "tracking"
    return p, frame


def test_outline_cannot_change_while_somebody_stands_in_front():
    # The person's outline aligns with one board edge and pulls the lower-right corner outward.
    p, frame = _locked_room()
    before = p.tracker.corners.copy()
    wrong = before + np.float32([[0, 0], [0, 0], [8, 2], [0, 0]])
    p.finder.find = lambda *a, **k: Detection(wrong.copy(), "edges", score=1.0)
    for i in range(45):
        seen = frame.copy()
        cv2.ellipse(seen, (640 + i % 5 * 3, 490), (115, 324), 0, 0, 360, (60, 60, 75), -1)
        r = p.process(seen, now=3 + i / 30)
    assert np.abs(p.tracker.corners - before).max() < 1.5 and r.status == "tracking"


def test_wrong_outline_is_corrected_once_nobody_is_there():
    p, frame = _locked_room()
    right = p.tracker.corners.copy()
    locks = p.tracker.locks
    p.tracker.corners = right + np.float32([[0, 0], [0, 0], [40, 5], [0, 0]])
    p._proven = False  # Acquire the lock during partial occlusion
    p.finder.find = lambda *a, **k: Detection(right.copy(), "edges", score=1.0)
    for i in range(40):
        p.process(frame, now=3 + i / 30)
    assert np.abs(p.tracker.corners - right).max() < 1.5 and p.tracker.locks == locks + 1


def test_writing_keeps_its_strength_over_the_person():
    from calypso.occlusion import ghost_overlay

    clean = np.full((200, 300, 3), 250, np.uint8)
    cv2.line(clean, (20, 100), (280, 100), (150, 60, 20), 6)
    raw = np.full_like(clean, 200)
    out = ghost_overlay(
        clean, raw, np.ones((200, 300), bool), strength=0.5, outline=None, ink_on_top=True
    )
    assert 215 < out[50, 150].mean() < 235
    assert (out[100, 150] <= clean[100, 150]).all()


def test_person_overlay_has_a_soft_edge_and_leaves_no_grey_halo():
    from calypso.occlusion import person_overlay

    clean = np.full((200, 300, 3), 250, np.uint8)
    raw = np.full_like(clean, 170)  # Low-contrast camera sample of the bare board
    raw[:, 120:180] = (40, 60, 90)  # Person overlaps the board
    matte = np.zeros((200, 300), np.float32)
    matte[:, 100:200] = 1  # Foreground outline extends 20 px too far
    matte = cv2.GaussianBlur(matte, (0, 0), 3)
    out = person_overlay(clean, raw, matte, (170, 170, 170), 0.5)
    assert out[:, 100:118].min() > 240 and out[100, 150].mean() < 200
    assert np.array_equal(out[:, :80], clean[:, :80])
    assert person_overlay(clean, raw, matte * 0, (170, 170, 170), 0.5) is clean


@pytest.mark.parametrize("size", [35, 110])
def test_coloured_writing_beside_the_person_is_let_in_and_a_missed_sleeve_is_not(size):
    from calypso.occlusion import StableBoard

    blank = np.full((640, 960, 3), 225, np.uint8)
    written, clean = blank.copy(), blank.copy()
    cv2.rectangle(
        written, (700, 200), (700 + size, 200 + size), (225, 205, 195), -1
    )  # Touching letter strokes
    clean[200 : 200 + size, 700 : 700 + size] = (190, 90, 50)
    mask = np.zeros(blank.shape[:2], bool)
    mask[300:, 60:260] = True  # Model-detected person mask
    written[420:540, 262:400] = clean[420:540, 262:400] = (
        190,
        205,
        225,
    )  # Pale sleeve missed by segmentation
    seen = [np.where(mask[:, :, None], np.uint8(60), img) for img in (clean, written)]
    kept = StableBoard()
    kept.update(blank, blank, now=0)
    for i in range(1, 25):
        out = kept.update(*seen, now=i / 8, person_mask=mask)
    assert out[217, 717].max() < 200
    assert out[480, 330].min() > 215 and out[500, 160].min() > 215


def test_a_word_that_leads_up_to_the_hand_is_let_in():
    from calypso.occlusion import StableBoard

    blank = np.full((640, 960, 3), 225, np.uint8)
    raw, clean = blank.copy(), blank.copy()
    for img, colour in ((raw, (120, 110, 200)), (clean, (60, 50, 200))):
        for x in range(300, 640, 34):  # bold red strokes, joined at the top
            cv2.line(img, (x, 200), (x, 290), colour, 16)
        cv2.line(img, (300, 200), (640, 200), colour, 16)
    mask = np.zeros(blank.shape[:2], bool)
    mask[180:640, 640:800] = True  # Model mask for the hand and body
    raw[mask] = clean[mask] = 60
    kept = StableBoard()
    kept.update(blank, blank, now=0)
    for i in range(1, 14):
        out = kept.update(clean, raw, now=i / 8, person_mask=mask)
    assert out[250, 300].min() < 120 and out[250, 470].min() < 120
    assert out[400, 720].min() > 215


def test_ink_does_not_crawl_but_new_ink_shows_at_once():
    p, _ = _locked_room()
    page = np.full((400, 600, 3), 250, np.uint8)
    cv2.line(page, (50, 100), (550, 100), (120, 60, 30), 5, cv2.LINE_AA)
    moved = cv2.warpAffine(
        page, np.float32([[1, 0, 0], [0, 1, 0.3]]), (600, 400), borderValue=(250,) * 3
    )
    p._ink = None
    p._steady_ink(page)
    out = p._steady_ink(moved)
    assert np.abs(np.int32(out) - page).max() < 0.4 * np.abs(np.int32(moved) - page).max()
    cv2.line(moved, (50, 300), (550, 300), (120, 60, 30), 5)
    assert p._steady_ink(moved)[300, 300].max() < 130


def test_a_faint_trace_of_a_passing_person_goes_away():
    from calypso.occlusion import StableBoard

    board = np.full((640, 960, 3), 250, np.uint8)
    trace = board.copy()
    for y in range(100, 500, 40):
        cv2.line(trace, (200, y), (700, y + 25), (238, 238, 238), 2)
    raw = np.full_like(board, 205)
    kept = StableBoard()
    kept.update(trace, raw, now=0)  # Below the change threshold
    for i in range(1, 40):
        out = kept.update(board, raw, now=i / 8)
    assert out.min() > 248


def test_a_pushed_board_is_followed_while_half_of_it_is_hidden():
    from calypso.registration import PushedBoard

    rng = np.random.default_rng(3)
    board = np.full((600, 800, 3), 225, np.uint8)
    for _ in range(60):
        x, y = rng.integers(30, 740), rng.integers(30, 560)
        cv2.putText(board, chr(rng.integers(65, 90)), (int(x), int(y)), 0, 0.9, (60, 50, 40), 2)
    flat = np.float64([[-0.67, -0.5], [0.67, -0.5], [0.67, 0.5], [-0.67, 0.5]])

    def look(slide, closer, turn, down=0.0):
        """Return a 1.34 x 1 board, turned by 35 degrees and seen with a 70 degree lens."""
        a = np.radians(35) + turn
        x = np.c_[
            flat[:, 0] * np.cos(a) + slide, flat[:, 1] + down, 1.9 + flat[:, 0] * np.sin(a) + closer
        ]
        q = np.float32(x[:, :2] / x[:, 2:] * 685 + (480, 360))
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [800, 0], [800, 600], [0, 600]]), q)
        return cv2.warpPerspective(board, H, (960, 720), borderValue=(70, 60, 50)), q

    (before, old), (after, new) = (
        look(0, 0, 0),
        look(0.04, 0.05, 0.06, 0.03),
    )  # Add a small camera displacement
    assert np.abs(new - old).max() > 15
    person = np.zeros((90, 120), np.uint8)
    person[:, :58] = 1  # Person covers the left half
    after[:, : 58 * 8] = 90
    pushed = PushedBoard()
    pushed.remember(before, old, None)
    assert (
        pushed.find(after, person, 1.0) is None
    )  # Require more than one detection for confirmation
    found = pushed.find(after, person, 2.0)
    assert np.abs(found - new).max() < 6
    pushed.remember(before, old, None)
    pushed.find(before, person * 0, 3.0)
    assert (
        np.abs(pushed.find(before, person * 0, 4.0) - old).max() < 1
    )  # Retain the current outline when the pose is unchanged


def test_corners_hidden_one_after_another_still_give_the_outline():
    from calypso.pipeline import usual_corners

    true = np.float32([[100, 120], [900, 100], [900, 700], [90, 710]])
    rng = np.random.default_rng(1)
    finds = []
    for i in range(60):
        q = true + rng.normal(0, 1.5, true.shape)
        hidden = i % 4 if i % 3 else 3  # Vary the corner covered by the person
        q[hidden] += (true.mean(axis=0) - q[hidden]) * rng.uniform(0.1, 0.5)
        finds.append(np.float32(q))
    assert np.abs(usual_corners(finds) - true).max() < 3
    assert usual_corners(finds[:8]) is None
