"""Desktop launcher, Windows identity matching and Docker's browser input."""

import sys
import threading
from http.client import HTTPConnection
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from calypso import camera_id, launcher
from calypso.browser_camera import PreviewHandler, PreviewServer
from scenes import QUAD_30, render


@pytest.mark.parametrize("backend", ["MSMF", "DSHOW"])
def test_windows_id_follows_backend_and_device_path(monkeypatch, backend):
    api = getattr(cv2, "CAP_" + backend)
    cameras = [
        SimpleNamespace(index=i, backend=api, path=f"usb-device-{i}", name="USB") for i in range(2)
    ]

    def enum(requested):
        assert requested == api
        return cameras

    monkeypatch.setitem(
        sys.modules, "cv2_enumerate_cameras", SimpleNamespace(enumerate_cameras=enum)
    )
    monkeypatch.setattr(camera_id.platform, "system", lambda: "Windows")
    monkeypatch.setattr(cv2.videoio_registry, "enumerateDevices",
                        lambda api: [SimpleNamespace(cam_idx=i, cam_name="USB") for i in (0, 1)], raising=False)
    a, b = [camera_id.identify(i, backend) for i in (0, 1)]
    assert a.key and b.key and a.key != b.key
    cameras[0].index, cameras[1].index = 1, 0
    assert camera_id.identify(1, backend) == a
    cameras[0].path = cameras[1].path
    assert camera_id.identify(1, backend).key is None
    cameras[0].path = None
    assert camera_id.identify(1, backend).key is None


@pytest.mark.parametrize("keys, expected", [
    (["2"], ["calibration-demo"]),
    (["4"], ["info"]),
    (["", ""], ["run", "--preset", "vr", "--source", "0"]),
    (["3", "1"], ["run", "--preset", "vr", "--source", "1", "--serve", "--host", "127.0.0.1"]),
])
def test_desktop_launcher(monkeypatch, keys, expected):
    entries = iter(keys)
    monkeypatch.setattr("builtins.input", lambda prompt: next(entries))
    monkeypatch.setattr(cv2.videoio_registry, "enumerateDevices", lambda api: [], raising=False)
    monkeypatch.setattr(launcher, "run", lambda args: args)
    monkeypatch.setattr(launcher, "download_model", lambda: None)
    assert launcher.main([]) == expected


def test_preview_is_local_and_processes_board():
    with PreviewServer(("127.0.0.1", 0), PreviewHandler) as srv:
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            port = srv.server_port
            headers = {"Origin": f"http://127.0.0.1:{port}", "Content-Type": "image/jpeg",
                       "X-Capture": "a" * 36}
            def send(path, body, hdr=headers):
                client = HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    client.request("POST", path, body, hdr)
                    response = client.getresponse()
                    return response.status, response.read()
                finally:
                    client.close()
            assert send("/frame", b"x", dict(headers, Origin="https://example.org"))[0] == 403
            assert send("/frame", b"bad")[0] == 400
            frame = render(QUAD_30, markers=False, seed=4).frame
            data = cv2.imencode(".jpg", cv2.resize(frame, (1280, 720)))[1].tobytes()
            for _ in range(6):
                status, result = send("/frame", data)
            assert status == 200
            view = cv2.imdecode(np.frombuffer(result, np.uint8), cv2.IMREAD_COLOR)
            assert view.mean() > 200 and view.min() < 100
            assert send("/stop", b"")[0] == 204
            assert srv.pipeline is srv.session is None
        finally:
            srv.shutdown()
            thread.join()
