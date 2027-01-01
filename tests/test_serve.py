"""Web viewer: start, JPEG delivery with timing headers, waiting requests and shutdown."""

import json
import re
import shutil
import socket
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from calypso import serve
from calypso.serve import BoardServer, qr_image, qr_terminal


@pytest.fixture
def srv():
    s = BoardServer("127.0.0.1", 0).start()
    s.poll_timeout = 0.3
    yield s
    s.stop()


def get(s, path, timeout=5):
    return urllib.request.urlopen(f"http://127.0.0.1:{s.port}{path}", timeout=timeout)


def board(v=200):
    img = np.full((300, 400, 3), v, np.uint8)
    cv2.putText(img, "x^2", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 6)
    return img


def test_frame_is_jpeg_with_timing_headers(srv):
    t = time.time()
    srv.publish(board(), t, status="tracking", proc_ms=7.5, angle=41.6)
    r = get(srv, "/frame.jpg?after=0")
    assert r.headers["Content-Type"] == "image/jpeg"
    assert int(r.headers["X-Calypso-Seq"]) == 1
    assert float(r.headers["X-Calypso-T"]) == pytest.approx(t * 1000, abs=1)
    assert r.headers["X-Calypso-Status"] == "tracking"
    assert r.headers["X-Calypso-Angle"] == "42"
    img = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (300, 400, 3)
    assert np.abs(img.astype(int) - board()).mean() < 3


def test_publish_copies_the_image(srv):
    """The pipeline reuses its buffers, so the server must copy the image."""
    img = board(200)
    srv.publish(img)
    img[:] = 0
    got = cv2.imdecode(np.frombuffer(get(srv, "/frame.jpg").read(), np.uint8), cv2.IMREAD_COLOR)
    assert got.mean() > 150


def test_long_poll_waits_for_a_newer_frame(srv):
    srv.publish(board(100))
    result = {}

    def viewer():
        r = get(srv, "/frame.jpg?after=1")
        result["seq"] = int(r.headers["X-Calypso-Seq"])
        result["t"] = time.monotonic()

    th = threading.Thread(target=viewer)
    th.start()
    time.sleep(0.1)
    assert "seq" not in result  # Request remains pending until a frame newer than 1 is available
    t_pub = time.monotonic()
    srv.publish(board(220))
    th.join(5)
    assert result["seq"] == 2
    assert result["t"] - t_pub < 0.1  # The next frame completes the pending request


def test_long_poll_times_out_with_no_content(srv):
    srv.publish(board())
    r = get(srv, "/frame.jpg?after=1")
    assert r.status == 204


def test_page_time_state_and_404(srv):
    assert b"Calypso" in get(srv, "/").read()
    t = json.loads(get(srv, "/time").read())["t"]
    assert abs(t - time.time() * 1000) < 1000
    srv.publish(board(), status="locked")
    assert json.loads(get(srv, "/state.json").read())["status"] == "locked"
    with pytest.raises(urllib.error.HTTPError) as e:
        get(srv, "/history.json")  # no history attached
    assert e.value.code == 404


def test_mjpeg_stream_sends_frames(srv):
    srv.publish(board())
    r = get(srv, "/stream.mjpg")
    assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
    head = r.read(200)
    assert b"--calypsoframe" in head and b"Content-Type: image/jpeg" in head
    r.close()


def test_stop_is_clean_and_frees_the_port():
    s = BoardServer("127.0.0.1", 0).start()
    port = s.port
    s.publish(board())
    t = time.monotonic()
    s.stop()
    assert time.monotonic() - t < 3
    with socket.socket() as sock:  # port is free again
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


def test_local_end_to_end_latency(srv):
    """Delay from publish to a received JPEG on this computer, without a network."""
    lat = []
    for k in range(10):
        t = time.time()
        srv.publish(np.full((1200, 1600, 3), 200, np.uint8), t)
        r = get(srv, f"/frame.jpg?after={k}")
        r.read()
        lat.append((time.time() - float(r.headers["X-Calypso-T"]) / 1000) * 1000)
    assert np.median(lat) < 100


def test_qr_code_decodes_to_the_url():
    url = "http://192.168.1.20:8000/"
    data, _, _ = cv2.QRCodeDetector().detectAndDecode(qr_image(url, 8))
    assert data == url
    lines = qr_terminal(url).splitlines()
    assert len(lines) > 10 and len({len(line) for line in lines}) == 1


def test_stream_uses_full_resolution_chroma(srv):
    image = np.full((160, 320, 3), 255, np.uint8)
    image[80, 20:300] = (238, 40, 32)
    srv.publish(image)
    jpeg = get(srv, "/frame.jpg").read()
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert np.median(np.ptp(decoded[80, 27:294], axis=1)) > 160


def test_usb_rehearsal_keeps_viewer_local_and_reports_assigned_port(capsys):
    from calypso.cli import start_server
    from calypso.settings import load

    settings = load("vr")
    settings.serve.host = "127.0.0.1"
    settings.serve.port = 0
    server = start_server(settings)
    try:
        info = capsys.readouterr().out
        assert server.url == f"http://127.0.0.1:{server.port}/"
        assert f"adb reverse tcp:{server.port} tcp:{server.port}" in info
        assert f"http://localhost:{server.port}/" in info
        assert "Wi-Fi" not in info
    finally:
        server.stop()


def test_viewer_script_parses(tmp_path):
    """The script of the viewer page has valid syntax."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    page = (Path(serve.__file__).parent / "web" / "index.html").read_text(encoding="utf-8")
    script = tmp_path / "page.js"
    script.write_text(
        "\n".join(re.findall(r"<script[^>]*>(.*?)</script>", page, re.S)), encoding="utf-8"
    )
    done = subprocess.run([node, "--check", str(script)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_camera_picture_is_sent_only_to_this_computer(srv):
    def ask(host):
        url = f"http://127.0.0.1:{srv.port}/camera.jpg"
        return urllib.request.urlopen(
            urllib.request.Request(url, headers={"Host": host}), timeout=3
        )

    room = np.full((720, 1280, 3), 90, np.uint8)
    srv.publish(board(), camera=room)
    with ask("localhost") as r:
        assert r.status == 204  # The server keeps a preview only after a viewer requests it
    srv.publish(
        board(), camera=room, corners=np.float32([[320, 180], [960, 180], [960, 540], [320, 540]])
    )
    with ask("localhost") as r:
        img = cv2.imdecode(np.frombuffer(r.read(), np.uint8), 1)
    assert img.shape == (540, 960, 3) and abs(int(img[300, 480].mean()) - 90) < 3
    assert img[135, 480, 1] > 150 and img[135, 240].min() > 200  # Detected edge and corner handle
    with pytest.raises(urllib.error.HTTPError) as refused:
        ask("board.example.com")
    assert refused.value.code == 403


def test_simulated_head_watches_the_board_and_moves_gently(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    page = (Path(serve.__file__).parent / "web" / "index.html").read_text(encoding="utf-8")
    head = page[page.index("function makeHead(") : page.index("let film = null;")]
    script = tmp_path / "head.js"
    script.write_text(
        """
        let seed = 7; const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
        const shown = {width: 1600, height: 1200};
        """
        + head
        + """
        const step = makeHead(() => [.3, .4], random), poses = [];
        for (let i = 0; i < 30 * 180; i++) { const h = step(i * 1000 / 30, 1.5); poses.push([h.yaw, h.pitch, h.at[2]]); }
        console.log(JSON.stringify(poses));""",
        encoding="utf-8",
    )
    done = subprocess.run([node, str(script)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    yaw, pitch, z = np.array(json.loads(done.stdout)).T
    assert (
        0.7 < (np.abs(yaw) < 0.24).mean() < 0.99
    )  # Facing roughly towards the board, with occasional side glances
    assert np.abs(yaw).max() < 0.5  # Keep the board visible throughout the motion
    assert np.abs(np.diff(yaw)).max() * 30 < 2.0  # Limit angular velocity in radians per second
    assert np.abs(pitch).max() < 0.4 and z.min() > -0.75 and z.max() < 0.1


def test_address_of_a_stream_is_not_sent(srv, monkeypatch):
    from calypso import camera_id

    monkeypatch.setattr(camera_id, "cameras", lambda: [(0, "Webcam")])
    srv.camera = "rtsp://user:secret@camera/1"
    assert json.loads(get(srv, "/cameras.json").read()) == {"now": None, "cameras": [[0, "Webcam"]]}


def test_smaller_pictures_for_a_slow_connection(srv):
    noise = np.random.default_rng(0).integers(-6, 7, (300, 400, 3))
    srv.publish(np.uint8(np.clip(board() + noise, 0, 255)))
    full, half, quarter = (get(srv, f"/frame.jpg?after=0&small={k}").read() for k in range(3))
    assert len(quarter) < len(half) < 0.6 * len(full)
    assert get(srv, "/frame.jpg?after=0").read() == full
    shapes = [cv2.imdecode(np.frombuffer(j, np.uint8), 1).shape for j in (half, quarter)]
    assert shapes == [(300, 400, 3), (225, 300, 3)]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_page_chooses_the_picture_size_from_the_connection():
    page = (Path(serve.__file__).parent / "web" / "index.html").read_text(encoding="utf-8")
    code = page[page.index("const SHARE") : page.index("async function pollFrames")]
    # Simulate consecutive link speeds over 40 frames each. Verify prompt recovery from a stall.
    code += """
    const sizes = [];
    for (const speed of [100, 20, 5, 100]) {
      for (let i = 0; i < 40; i++) { const b = 330000 * SHARE[small]; chooseSize(b, b * 8 / speed / 1000); }
      sizes.push(small);
    }
    chooseSize(330000, 400);
    for (let i = 0; i < 15; i++) { const b = 330000 * SHARE[small]; chooseSize(b, b * 8 / 100 / 1000); }
    console.log(JSON.stringify([...sizes, small]));"""
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [0, 1, 2, 0, 0]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_vr_pointer_ends_where_the_trigger_acts():
    page = (Path(serve.__file__).parent / "web" / "index.html").read_text(encoding="utf-8")
    code = (
        """const shown = {width: 1600, height: 1000}, SCENES = Array(7), done = [];
    const stepHistory = () => done.push('earlier'), setScene = i => done.push(i), goLive = () => done.push('live');
    """
        + page[page.index("function handParts(") : page.index("let scene = 0;")]
        + page[page.index("const DISTANCES") : page.index("const xrBtn")]
        + """
    const at = (x, y, back) => {                 // a controller at the head, pointing at x, y on the board
      const n = Math.hypot(x, y, 1.5), z = [-x / n, -y / n, (back ? -1 : 1) * 1.5 / n];
      return {handedness: 'left', gripSpace: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1], targetRaySpace: [1,0,0,0, 0,1,0,0, ...z,0, 0,0,0,1]};
    };
    const frame = {getPose: m => ({transform: {matrix: m}})};
    const hands = [at(.4, .2), at(0, -.61), at(1.5, 0), at(0, 0, true)];
    const drawn = handsNow({inputSources: hands}, frame, null);
    selectBoard({frame, inputSource: hands[1]}, null); selectBoard({frame, inputSource: hands[0]}, null);
    console.log(JSON.stringify({dots: drawn.map(h => h.dot), to: drawn[0].to, done, crop, mirrored: drawn[0].grip[0],
      reach: Math.max(...drawn[0].parts.flat(2).map(Math.abs))}));"""
    )
    out = json.loads(
        subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout
    )
    assert out["dots"] == [
        True,
        True,
        False,
        False,
    ]  # Aim at the board, toolbar, surrounding room and behind the viewer
    assert out["to"] == pytest.approx([0.4, 0.2, -1.5])
    assert out["done"] == [3]  # The toolbar centre selects the fourth room
    assert out["crop"] == pytest.approx([0.55, 0.1, 0.4])  # Zoom around the controller hit point
    assert out["mirrored"] == -1 and out["reach"] < 0.15  # Render a left hand at life size


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl to make a certificate")
def test_a_silent_connection_does_not_block_https(tmp_path):
    """A browser connection that sends nothing must not block other viewers."""
    key, cert = str(tmp_path / "key.pem"), str(tmp_path / "cert.pem")
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=calypso",
            "-keyout",
            key,
            "-out",
            cert,
        ],
        check=True,
        capture_output=True,
    )
    srv = BoardServer("127.0.0.1", 0, certfile=cert, keyfile=key).start()
    try:
        with socket.create_connection(("127.0.0.1", srv.port)):
            time.sleep(0.2)
            with urllib.request.urlopen(
                srv.url, timeout=3, context=ssl._create_unverified_context()
            ) as r:
                assert r.status == 200
    finally:
        srv.stop()
