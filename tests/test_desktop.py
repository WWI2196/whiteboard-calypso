"""Desktop launcher and camera identity on Windows."""

import sys
from types import SimpleNamespace

import cv2
import pytest

from calypso import camera_id, launcher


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
    monkeypatch.setattr(
        cv2.videoio_registry,
        "enumerateDevices",
        lambda api: [SimpleNamespace(cam_idx=i, cam_name="USB") for i in (0, 1)],
        raising=False,
    )
    a, b = [camera_id.identify(i, backend) for i in (0, 1)]
    assert a.key and b.key and a.key != b.key
    cameras[0].index, cameras[1].index = 1, 0
    assert camera_id.identify(1, backend) == a
    cameras[0].path = cameras[1].path
    assert camera_id.identify(1, backend).key is None
    cameras[0].path = None
    assert camera_id.identify(1, backend).key is None


@pytest.mark.parametrize(
    "keys, expected",
    [
        (["2"], ["calibration-demo"]),
        (["4"], ["info"]),
        (["", ""], ["run", "--preset", "vr", "--source", "0"]),
        (["3", "1"], ["run", "--preset", "vr", "--source", "1", "--serve", "--host", "127.0.0.1"]),
    ],
)
def test_desktop_launcher(monkeypatch, keys, expected):
    entries = iter(keys)
    monkeypatch.setattr("builtins.input", lambda prompt: next(entries))
    monkeypatch.setattr(cv2.videoio_registry, "enumerateDevices", lambda api: [], raising=False)
    monkeypatch.setattr(launcher, "run", lambda args: args)
    monkeypatch.setattr(launcher, "download_model", lambda: None)
    assert launcher.main([]) == expected


def test_info_lists_the_connected_cameras(monkeypatch, capsys):
    from calypso import camera_id, cli

    monkeypatch.setattr(camera_id, "cameras", lambda: [(0, "Laptop"), (1, "USB Camera")])
    assert cli.main(["info"]) == 0
    assert "camera 1: USB Camera" in capsys.readouterr().out
