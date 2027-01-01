"""Measurement of processed and delivered frames."""

import numpy as np
import pytest

from calypso.overlay import draw_camera
from calypso.perf import DeviceMeter
from calypso.pipeline import FrameResult


def _run(step, camera=30, seconds=3):
    """Process every `step`-th frame of the camera."""
    m = DeviceMeter()
    for fid in range(0, camera * seconds + 1, step):
        m.update(fid, {"detect": 4.0, "clean": 9.0, "total": 14.0}, now=fid / camera, cpu=0.0)
    return m


@pytest.mark.parametrize("step, level", [(1, "Good"), (4, "Struggling")])
def test_level_follows_skipped_frames(step, level):
    m = _run(step)
    assert m.level == level
    assert m.camera_fps == pytest.approx(30, abs=1) and m.fps == pytest.approx(30 / step, abs=1)
    assert m.frame_ms == pytest.approx(14) and m.slowest == "clean"


def test_slow_camera_is_not_blamed_on_the_computer():
    m = _run(1, camera=8)
    assert m.level == "Good" and "camera" in m.advice()


def test_reconnected_camera_and_pause_start_a_new_measurement():
    m = _run(1)
    m.update(2, {"total": 1.0}, now=3.1, cpu=0.0)  # ids restart
    m.update(400, {"total": 1.0}, now=60.0, cpu=0.0)  # long pause
    assert m.level == "Good" and m.camera_fps == pytest.approx(30, abs=1)


@pytest.mark.parametrize("details", [False, True])
def test_camera_window_shows_the_device_line(details):
    frame = np.zeros((720, 1280, 3), np.uint8)
    extra = {"details": details, "live": True}
    without = draw_camera(frame, FrameResult(), extra)
    assert np.array_equal(
        without, draw_camera(frame, FrameResult(), {**extra, "meter": DeviceMeter()})
    )
    assert not np.array_equal(
        without, draw_camera(frame, FrameResult(), {**extra, "meter": _run(4)})
    )
