"""A live run continues after an error and reports clearly why it cannot start."""

import json
import socket
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from calypso import capture, cli
from calypso.pipeline import Pipeline


class Camera:
    """Live source that returns a new frame on every read and then raises KeyboardInterrupt."""

    is_live, fps = True, 30.0

    def __init__(self, pictures):
        self.left, self.released = pictures, False

    def read(self):
        if not self.left:
            raise KeyboardInterrupt
        self.left -= 1
        return np.full((120, 160, 3), 90, np.uint8), self.left

    def release(self):
        self.released = True


@pytest.fixture
def camera(monkeypatch):
    cam = Camera(5)
    monkeypatch.setattr(capture, "open_source", lambda *a, **k: cam)
    return cam


def test_one_failed_picture_does_not_end_a_live_run(camera, monkeypatch, capsys):
    process, calls = Pipeline.process, []

    def sometimes(self, frame, now=None):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("odd picture")
        return process(self, frame, now=now)

    monkeypatch.setattr(Pipeline, "process", sometimes)
    assert cli.main(["--headless", "--no-segmenter"]) == 130  # Ctrl-C ends the session
    assert len(calls) == 5 and camera.released
    assert "odd picture" in capsys.readouterr().err


def test_a_clip_still_reports_errors(camera, monkeypatch):
    camera.is_live = False
    monkeypatch.setattr(Pipeline, "process", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        cli.main(["--headless", "--no-segmenter"])


def test_port_in_use_is_explained(camera, capsys):
    with socket.socket() as busy:
        busy.bind(("0.0.0.0", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert cli.main(["--headless", "--no-segmenter", "--serve", "--port", str(port)]) == 2
    assert camera.released and f"port {port}" in capsys.readouterr().err


def test_failed_cleaning_job_is_dropped():
    from concurrent.futures import Future

    from calypso.settings import Settings

    pipe = Pipeline(Settings())
    broken = Future()
    broken.set_exception(ValueError("once"))
    pipe._mask, pipe._mask_job = None, broken
    with pytest.raises(ValueError):
        pipe._follow_person(None, np.zeros((4, 2)), (8, 8))
    assert pipe._mask_job is None
    pipe.close()


def test_camera_is_changed_from_the_viewer(monkeypatch, capsys):
    from calypso import camera_id

    names = [
        (0, "RealSense Depth"),
        (1, "RealSense with RGB"),
        (2, "MacBook Pro Camera"),
        (3, "Broken"),
    ]
    monkeypatch.setattr(camera_id, "cameras", lambda: names)
    assert [camera_id.find_camera(n) for n in ("realsense", "macbook", "zoom")] == [1, 2, None]
    opened, answers = [], []

    class Live(Camera):
        def __init__(self, spec):
            super().__init__(10**6)
            self.spec = spec
            opened.append(self)

        def read(self):
            time.sleep(0.01)
            if len(answers) == 5:
                raise KeyboardInterrupt
            return super().read()

    def open_camera(spec, *a, **k):
        if spec == "3":
            raise SystemExit("No frames")
        return Live(int(spec))

    start = cli.start_server

    def start_and_choose(s, history=None):
        srv = start(s, history)

        def ask(path, **headers):
            req = urllib.request.Request(
                f"http://localhost:{srv.port}{path}",
                headers=headers,
                method="POST" if headers else "GET",
            )
            try:
                with urllib.request.urlopen(req, timeout=9) as r:
                    answers.append(json.loads(r.read())["now"])
            except urllib.error.HTTPError as exc:
                answers.append(exc.code)

        def choose():
            page = f"http://localhost:{srv.port}"
            while srv.camera is None:
                time.sleep(0.01)
            ask("/cameras.json")
            ask("/camera?id=2", Origin="http://evil.example")
            ask("/camera?id=2", Origin=page)
            ask("/camera?id=3", Origin=page)
            ask("/camera?id=99", Origin=page)

        threading.Thread(target=choose, daemon=True).start()
        return srv

    monkeypatch.setattr(capture, "open_source", open_camera)
    monkeypatch.setattr(cli, "start_server", start_and_choose)
    cli.main(
        [
            "--headless",
            "--no-segmenter",
            "--serve",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--source",
            "1",
        ]
    )
    assert answers == [
        1,
        403,
        2,
        2,
        2,
    ]  # Reject cross-origin selection and retain the old camera when the replacement fails
    assert [c.spec for c in opened] == [1, 2] and all(c.released for c in opened)
