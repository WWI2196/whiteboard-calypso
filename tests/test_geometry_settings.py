"""Aspect ratio estimation, board size and settings."""

import numpy as np
import pytest

from calypso.geometry import BoardModel, estimate_aspect, order_corners, output_size
from calypso.settings import PRESETS, load
from scenes import camera_corners


def test_order_corners():
    q = np.float32([[10, 100], [100, 100], [10, 10], [100, 10]])
    assert np.array_equal(
        order_corners(q), np.float32([[10, 10], [100, 10], [100, 100], [10, 100]])
    )


def test_board_model():
    m = BoardModel.parse("120x90", 6, 2)
    assert m.aspect == pytest.approx(4 / 3)
    assert np.allclose(m.marker_corners(2)[2], [118, 88])


@pytest.mark.parametrize("yaw", [0, 20, 35, 50, 60])
@pytest.mark.parametrize("pitch", [0, 10])
@pytest.mark.parametrize("board", [(120, 90), (240, 120)])
def test_estimate_aspect_zhang_he(yaw, pitch, board):
    """One view determines the true proportions of the board, even at 60 degrees."""
    c = camera_corners(yaw, pitch, board_cm=board)
    a, f = estimate_aspect(c, (1920, 1080))
    assert a == pytest.approx(board[0] / board[1], rel=0.025)
    if yaw and pitch:
        assert f == pytest.approx(1400, rel=0.02)  # focal length recovered too


def test_output_size():
    assert output_size(4 / 3, 1600) == (1600, 1200)
    assert output_size(0.5, 1000) == (500, 1000)


def test_presets_and_validation(tmp_path):
    for p in PRESETS:
        load(p)
    assert load("far").detect.far is True
    cfg = tmp_path / "c.toml"
    cfg.write_text('preset = "vr"\n[board]\nsize_cm = "180x120"\nmarker_cm = 15\nmargin_cm = 3\n')
    s = load(config=cfg)
    assert s.clean.preset == "natural" and s.board.model().width == 180
    assert s.detect.method == "edges" and s.occlusion.enabled and not s.occlusion.ghost
    cfg.write_text('preset = "vr"\n[clean]\npreset = "dark"\n')
    assert load(config=cfg).clean.preset == "dark"
    cfg.write_text('[detect]\nmethod = "magic"\n')
    with pytest.raises(ValueError, match="detect.method"):
        load(config=cfg)
    cfg.write_text("[detect]\nnot_a_setting = 1\n")
    with pytest.raises(ValueError, match="unknown setting"):
        load(config=cfg)


def test_board_size_is_a_multiple_of_8():
    """Fast resampling requires whole reduction factors (see ShapeLock.update)."""
    from calypso.track import ShapeLock

    for yaw in (0, 25, 40, 55):
        c = camera_corners(yaw)
        for lock in ShapeLock(1600), ShapeLock(1000, aspect=1.37):
            for _ in range(20):
                w, h = lock.update(c, 1, (1920, 1080))
                assert w % 8 == 0 and h % 8 == 0 and max(w, h) in (1600, 1000)
