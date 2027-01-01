"""Video recording from the camera window."""

import time

import cv2
import numpy as np

from calypso import recorder
from calypso.overlay import RECORD_AT, SETTINGS_AT, draw_camera
from calypso.pipeline import FrameResult
from calypso.recorder import PANEL, Recorder, side_by_side, videos_folder


def test_a_recording_has_both_pictures_and_plays_at_the_right_speed(tmp_path):
    camera, board = (
        np.full((1080, 1920, 3), (200, 60, 60), np.uint8),
        np.full((1000, 1600, 3), 250, np.uint8),
    )
    rec = Recorder(tmp_path / "new folder")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.5:  # Simulate capture at 10 fps
        rec.add(camera, None, board)
        time.sleep(0.1)
    path = rec.stop()
    cap = cv2.VideoCapture(str(path))
    ok, first = cap.read()
    assert ok and first.shape == (PANEL[1], 2 * PANEL[0], 3)
    # Check the colour of the camera panel
    assert abs(first[360, 640].astype(int) - (200, 60, 60)).max() < 25
    assert first[360, 640 + PANEL[0]].min() > 235  # Check the brightness of the board panel
    assert 1.1 < cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) < 2.2


def test_a_slow_encoder_does_not_extend_the_recording(tmp_path, monkeypatch):
    real_open = recorder._open

    def slow_open(*args):
        time.sleep(1.5)
        return real_open(*args)

    monkeypatch.setattr(recorder, "_open", slow_open)
    rec = Recorder(tmp_path)
    picture = np.zeros((72, 128, 3), np.uint8)
    rec.add(picture, None, picture)
    time.sleep(0.3)
    assert rec.stop() is not None
    assert rec.frames / rec.fps < 0.8


def test_a_folder_that_cannot_be_written_gives_an_error_not_a_crash(tmp_path):
    (tmp_path / "file").write_text("x")
    rec = Recorder(tmp_path / "file")
    rec.add(np.zeros((72, 128, 3), np.uint8), None, None)
    assert rec.stop() is None and rec.error is not None


def test_recordings_go_to_a_real_folder_of_the_user():
    folder = videos_folder()
    assert folder.is_absolute() and "%" not in str(folder)


def test_the_board_outline_is_in_the_recording():
    camera = np.zeros((720, 1280, 3), np.uint8)
    corners = np.float32([[100, 100], [900, 100], [900, 600], [100, 600]])
    out = side_by_side(camera, corners, None)
    assert out[100, 500].max() > 150 and out[300, 500].max() == 0


def test_the_record_button_shows_the_time_and_does_not_overlap_settings():
    assert RECORD_AT[1] < SETTINGS_AT[0]
    frame = np.full((1080, 1920, 3), 120, np.uint8)
    idle = draw_camera(frame, FrameResult(), {"live": True})
    on = draw_camera(frame, FrameResult(), {"live": True, "recording": 754})
    changed = np.flatnonzero(cv2.absdiff(idle, on).max(axis=(0, 2)))
    k = 1920 / 940
    # The widest recording label must fit before the Settings button.
    assert (
        changed.size and changed[0] >= RECORD_AT[0] * k and changed[-1] <= SETTINGS_AT[0] * k + 10
    )


def test_shrinking_gives_the_same_picture_for_every_camera_size():
    from calypso.geometry import shrink

    noise = np.random.default_rng(1).integers(0, 255, (1440, 1920, 3), np.uint8)
    scene = cv2.GaussianBlur(noise, (0, 0), 6)
    cv2.rectangle(scene, (400, 300), (1500, 1100), (240, 240, 240), 9)
    for w, h in ((1920, 1080), (1760, 1328), (1280, 720), (640, 480), (333, 251)):
        frame = cv2.resize(scene, (w, h))
        size = (320, round(320 * h / w))
        assert (
            cv2.absdiff(
                shrink(frame, size), cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            ).mean()
            < 2.5
        )
