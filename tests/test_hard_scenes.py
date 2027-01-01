"""Harder synthetic scenes: busy rooms, low light, motion blur, a person in a dim room.
Same 15 px rule as bench/stress.py. Thresholds are the measured results minus one or two
scenes; bench/stress.md has the full numbers."""

import pytest

from calypso.detect import BoardFinder
from calypso.track import Tracker
from scenes import MODEL, busy_room, corner_error, render

N = 15


def found(finder, scenes):
    return sum(
        d is not None and corner_error(d.corners, sc.corners) < 15
        for sc in scenes
        for d in [finder().find(sc.frame)]
    )


def rooms(markers=False, **kw):
    out = []
    for k in range(N):
        q, items, wall = busy_room(700 + k)
        out.append(render(q, markers=markers, clutter=items, wall=wall, seed=k, **kw))
    return out


@pytest.mark.parametrize("kw,need", [({}, 15), (dict(exposure=0.35, noise=8), 14),
                                     (dict(exposure=0.2, noise=10), 14), (dict(motion_blur=15), 12)])
def test_edges_in_hard_rooms(kw, need):
    assert found(lambda: BoardFinder("edges"), rooms(**kw)) >= need


@pytest.mark.parametrize("kw", [dict(exposure=0.2, noise=10), dict(exposure=0.35, noise=8)])
def test_markers_in_dim_busy_rooms(kw):
    assert found(lambda: BoardFinder("aruco", MODEL), rooms(markers=True, **kw)) == N


def test_auto_falls_back_to_edges_when_blur_smears_the_markers():
    scenes = rooms(markers=True, motion_blur=15)
    assert found(lambda: BoardFinder("aruco", MODEL), scenes) == 0  # markers unreadable
    assert found(lambda: BoardFinder("auto", MODEL), scenes) >= 12


def test_tracker_keeps_the_board_when_a_person_walks_into_a_dim_busy_room():
    ok = 0
    for k in range(N):
        q, items, wall = busy_room(700 + k)
        kw = dict(markers=False, clutter=items, wall=wall, exposure=0.35, noise=8)
        finder, t = BoardFinder("edges"), Tracker()
        clear = render(q, seed=k, **kw)
        for _ in range(3):
            d = finder.find(clear.frame, prior=t.corners)
            t.update(d.corners if d else None)
        for j in range(30):
            sc = render(
                q, seed=100 + j, people=[(q[3][0] - 200 + 15 * j, q[3][1] + 120, 150, 300)], **kw
            )
            d = finder.find(sc.frame, prior=t.corners)
            t.update(d.corners if d else None)
        ok += t.corners is not None and corner_error(t.corners, sc.corners) < 15
    assert ok >= N - 2


def test_tracker_does_not_relock_onto_another_object():
    """Fixed camera: a consistent detection of a bigger object elsewhere (a door) is not
    the board coming back into view."""
    import numpy as np
    board = np.float32([[600, 300], [1100, 280], [1100, 650], [600, 640]])
    door = np.float32([[1300, 100], [1700, 100], [1700, 1000], [1300, 1000]])
    t = Tracker()
    for _ in range(Tracker.ACQUIRE):
        t.update(board)
    for _ in range(10):
        t.update(door)
    assert corner_error(t.corners, board) < 1
