"""Exercise the desktop calibration controller without a camera or display."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from calypso.guided import Setup, example, profile_dir, run_setup
from calypso.pipeline import Pipeline
from scenes import load_strong as load


def test_manual_poses_and_persistence(monkeypatch, tmp_path):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    size = (960, 540)
    ui = Setup("1", size, None)
    frame = example(0)
    ui.draw(frame)
    assert ui.click(50, 500) == 13
    ui.step(13, frame, None)
    ui.step(255, frame, None)
    ui.step(13, None, None)
    ui.step(13, np.zeros_like(frame), None)
    assert not ui.collector.obj
    ui.step(13, frame, None)
    ui.step(13, frame, None)
    assert len(ui.collector.obj) == 1
    ui.step(ord("u"), frame, None)
    ui.step(ord("f"), frame, None)
    assert ui.mode == "capture"
    for i in range(15):
        ui.step(13, example(i), None)
        assert len(ui.collector.obj) == i + 1
    ui.step(10, cv2.warpAffine(frame, np.float32([[1, 0, 140], [0, 1, 75]]), size), None)
    assert len(ui.collector.obj) == 16
    with ThreadPoolExecutor() as pool:
        ui.step(ord("f"), frame, pool)
        assert ui.mode == "processing"
    ui.step(255, frame, None)
    assert ui.mode == "done" and ui.result.rms < 1
    assert ui.path.is_file()
    (ui.folder / "bad.json").write_text("bad")
    assert not Setup("0", size, None).saved
    assert not Setup("1", (1280, 720), None).saved
    assert "secret" not in str(profile_dir("https://secret", size))

    class Source:
        def read(self):
            return frame, 1

        def age(self):
            return 0

    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv2, "waitKey", lambda t: ord("r"))
    settings = load()
    settings.camera.source = "1"
    pipe = Pipeline(settings)
    pipe.set_corners(np.float32([[1, 1], [900, 1], [900, 490], [1, 490]]))
    run_setup(Source(), frame, pipe, {})
    assert pipe.manual is None
    assert pipe.process(frame).frame is not None
    np.testing.assert_allclose(pipe.K, ui.result.K)
    assert pipe.s.camera.calibration == str(ui.path)


def test_poor_fit_requires_confirmation(monkeypatch, tmp_path):
    from concurrent.futures import Future
    from calypso.calibrate import Calibration

    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    ui = Setup("0", (960, 540), None)
    ui.mode = "processing"
    ui.job = Future()
    ui.job.set_result(Calibration(np.eye(3), np.zeros(5), ui.size, 2., 8))
    ui.step(255, None, None)
    assert ui.mode == "review" and not ui.folder.exists()
    ui.step(13, None, None)
    assert ui.mode == "capture" and ui.path is None
    assert ui.step(27, None, None)
    assert not ui.folder.exists()


def test_demo_is_manual_and_never_reads_or_writes_profiles(monkeypatch):
    from calypso import guided

    live = Setup("1", (1920, 1080), None)
    def forbidden(*args):
        raise AssertionError("unexpected demo side effect")

    for name in ("save", "profiles", "profile_dir"):
        monkeypatch.setattr(guided, name, forbidden)
    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    live.draw(example(0))
    live.step(live.click(780, 500), None, None)
    demo = live.practice
    assert demo.demo
    live.step(13, None, None)
    live.step(ord("u"), None, None)
    live.step(ord("f"), None, None)
    assert demo.mode == "capture"
    for i in range(15):
        live.draw(None, False)
        live.step(255, None, None)
        assert len(demo.collector.obj) == i
        live.step(13, None, None)
    live.step(13, None, None)
    assert len(demo.collector.obj) == 15
    with ThreadPoolExecutor() as worker:
        live.step(ord("f"), None, worker)
        assert demo.mode == "processing"
        live.draw(None)
    live.step(255, None, None)
    live.draw(None)
    assert demo.mode == "done" and demo.result.views == 15
    assert demo.result.rms < 1 and demo.path is None
    live.step(ord("d"), None, None)
    assert not demo.collector.obj and demo.result is None
    live.step(27, None, None)
    assert live.practice is None and live.mode == "settings"
    assert live.path is live.result is live.active is None
