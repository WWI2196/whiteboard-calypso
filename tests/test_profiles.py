"""The lens profile is selected by camera identity and frame size, not by camera number."""

import json

import cv2
import numpy as np
import pytest

from calypso import camera_id, guided
from calypso.calibrate import Calibration
from calypso.camera_id import Device
from calypso.pipeline import Pipeline
from calypso.settings import load

SIZE = (960, 540)
LENS = Device("Test camera", "unique-device")
OTHER = Device("Test camera", "another-device")


def sample(focal=750.0):
    return Calibration(
        np.array([[focal, 0.0, 480], [0.0, focal, 270], [0.0, 0.0, 1.0]]),
        np.array([-0.02, 0.03, 0.004, 0.0, 0.0]),
        SIZE,
        0.41,
        15,
    )


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    return guided.profile_dir(LENS.key, SIZE)


def drive(monkeypatch, pipe, *keys, connection=(1, LENS)):
    frame = np.zeros((540, 960, 3), np.uint8)

    class Source:
        def snapshot(self):
            return frame, 1, connection

        def age(self):
            return 0

    sequence = iter(keys)
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv2, "waitKey", lambda t: next(sequence))
    return guided.run_setup(Source(), frame, pipe, {"connection": (1, LENS)})


def test_profile_switch_restart_and_disable(folder, monkeypatch):
    pipe = Pipeline(load())
    for name, f in [("a", 710.0), ("b", 850.0)]:
        folder.mkdir(parents=True, exist_ok=True)
        sample(f).save(folder / (name + ".json"))
    drive(monkeypatch, pipe, 9, ord("r"))
    assert pipe.calibration.K[0, 0] == 710
    # Camera moved to a different USB slot, same device.
    pipe = Pipeline(load())
    pipe.s.camera.source = "2"
    guided.restore_profile(pipe, LENS, SIZE, initial=True)
    assert pipe.calibration.K[0, 0] == 710
    drive(monkeypatch, pipe, ord("a"), 27)
    assert pipe.calibration is not None
    guided.restore_profile(pipe, LENS, SIZE, initial=False)
    assert pipe.calibration is pipe.K is pipe.undistort is None
    drive(monkeypatch, pipe, ord("a"), ord("r"))
    assert pipe.calibration.K[0, 0] == 850
    drive(monkeypatch, pipe, ord("x"))
    assert pipe.calibration is None
    guided.restore_profile(pipe, LENS, SIZE, initial=True)
    assert pipe.calibration is None and len(list(guided.profiles(folder, SIZE))) == 2


def test_resolution_identity_and_reconnect(folder, monkeypatch):
    path = guided.save(folder, sample())
    guided.remember(folder, True, path.name)
    pipe = Pipeline(load())
    for device, size in [(OTHER, SIZE), (LENS, (1920, 1080)), (Device("Unknown"), SIZE)]:
        guided.restore_profile(pipe, LENS, SIZE, initial=True)
        pipe.process(np.zeros((540, 960, 3), np.uint8))
        assert pipe.K[0, 0] == 750
        guided.restore_profile(pipe, device, size, initial=False)
        assert pipe.calibration is pipe.K is pipe.shape.K is pipe.undistort is None
    assert "reconnected" in drive(monkeypatch, pipe, connection=(2, LENS))


def test_active_panel_shows_effective_parameters_while_browsing(folder, monkeypatch):
    guided.save(folder, sample(950.0))
    pipe = Pipeline(load())
    pipe.set_calibration(sample(600.0).scaled_to((1920, 1080)), "external.json")
    guided.restore_profile(pipe, LENS, SIZE, initial=True)
    pipe.process(np.zeros((540, 960, 3), np.uint8))
    lines = []
    monkeypatch.setattr(guided, "label", lambda img, text, *args: lines.append(text))
    drive(monkeypatch, pipe, 27)
    assert "external.json" in lines
    assert any("fx  600.000" in line for line in lines)
    assert any("k1   -0.02" in line for line in lines)
    assert not any("fx  950" in line for line in lines)


def test_old_profile_requires_manual_adoption(folder, monkeypatch):
    pipe = Pipeline(load())
    old = guided.save(guided.profile_dir("0", SIZE), sample())
    guided.restore_profile(pipe, LENS, SIZE, initial=True)
    assert pipe.calibration is None
    drive(monkeypatch, pipe, ord("r"))
    assert old.exists() and guided.preference(folder)[1]
    guided.restore_profile(pipe, LENS, SIZE, initial=False)
    assert pipe.calibration.K[0, 0] == 750.0


def test_no_fallback_to_unselected_or_corrupt_profile(folder):
    guided.save(folder, sample())
    pipe = Pipeline(load())
    guided.remember(folder, True, "missing.json")
    for bad in ("{", "null", '{"K": []}', '{"dist": [1]}'):
        (folder / "missing.json").write_text(bad)
        guided.restore_profile(pipe, LENS, SIZE, initial=True)
        assert pipe.calibration is None
    (folder / "preferences.json").write_text("bad")
    guided.restore_profile(pipe, LENS, SIZE, initial=True)
    assert pipe.calibration is None


def test_mac_device_order_and_missing_identity(monkeypatch):
    monkeypatch.setattr(camera_id.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(cv2.videoio_registry, "enumerateDevices", None, raising=False)
    devices = [["Webcam", "one"], ["Webcam", "two"]]
    monkeypatch.setattr(camera_id.subprocess, "check_output", lambda *a, **kw: json.dumps(devices))
    a, b = camera_id.identify(0), camera_id.identify(1)
    assert a.key and a.key != b.key
    devices.reverse()
    assert camera_id.identify(1) == a
    devices[0] = devices[1]
    assert camera_id.identify(0).key is None
    assert camera_id.identify(2).key is None
    assert camera_id.identify("rtsp://secret").key is None


def test_guided_capture_links_new_profile_without_manual_selection(folder, monkeypatch):
    pipe = Pipeline(load())
    connection = (1, LENS)

    class GuidedSource:
        def snapshot(self):
            return guided.example(min(14, max(0, len(ui["setup"].collector.obj)))), 1, connection

        def age(self):
            return 0

    ui = {"connection": connection}

    limit = iter(range(22))

    def key(_):
        next(limit)  # Fail promptly if a pose stops advancing.
        session = ui["setup"]
        if session.mode == "processing":
            session.job.result(timeout=10)
            return 255
        if session.mode == "capture" and len(session.collector.obj) == 15:
            return ord("f")
        assert session.mode in ("settings", "capture", "done")
        return 13

    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "waitKey", key)
    guided.run_setup(GuidedSource(), guided.example(0), pipe, ui)
    enabled, selected = guided.preference(folder)
    assert enabled and str(folder / selected) == pipe.s.camera.calibration
    restarted = Pipeline(load())
    guided.restore_profile(restarted, LENS, SIZE, initial=True)
    assert restarted.calibration.views == 15
    np.testing.assert_allclose(restarted.calibration.K, pipe.calibration.K)
    np.testing.assert_allclose(restarted.calibration.dist.ravel(), pipe.calibration.dist.ravel())
