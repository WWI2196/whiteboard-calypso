"""Web viewer: the live board for phones, computers and VR headsets.

```mermaid
flowchart LR
    PIPE["Pipeline<br/>publish()"] --> SLOT["Latest frame"]
    SLOT -->|"JPEG, once per frame"| POLL["/frame.jpg?after=N"]
    SLOT --> MJPEG["/stream.mjpg"]
    POLL --> PAGE["web/index.html"]
```

The server uses only the standard library. The page requests `/frame.jpg?after=<seq>` and the server
answers when a newer frame exists. The answer contains the capture time (`X-Calypso-T`), and `/time`
provides the clock difference between devices, so the page can show the total delay.

The same page has two roles. On the camera computer it can also change the camera and include the
camera picture in a VR recording. Other devices receive only the board.

The MJPEG endpoint follows diegosg-dev/tabula. WebXR requires a secure page: HTTPS (`--cert`,
`--key`), or localhost, for example through `adb reverse`.
"""

from __future__ import annotations

import json
import socket
import ssl
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .geometry import shrink
from .history import board_jpeg

BOUNDARY = "calypsoframe"
OUTLINE = (60, 200, 90)  # Detected board crop in BGR format


def lan_ip() -> str:
    """Return the address of this computer on the local network."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(
            ("10.255.255.255", 1)
        )  # Connecting a UDP socket selects a route without sending traffic
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def qr_matrix(text: str) -> np.ndarray:
    """Return the modules of a QR code, where True is dark."""
    img = cv2.QRCodeEncoder.create().encode(text)
    return img < 128


def qr_terminal(text: str) -> str:
    """Return a QR code as text with two modules per character."""
    m = np.pad(qr_matrix(text), 2)  # Wider blank margin around the QR code
    if m.shape[0] % 2:
        m = np.pad(m, ((0, 1), (0, 0)))
    chars = {(False, False): "█", (True, True): " ", (True, False): "▄", (False, True): "▀"}
    return "\n".join(
        "".join(chars[(bool(m[y, x]), bool(m[y + 1, x]))] for x in range(m.shape[1]))
        for y in range(0, m.shape[0], 2)
    )


def qr_image(text: str, px: int = 6) -> np.ndarray:
    """Return a QR code as a BGR image for the camera window."""
    m = np.pad(qr_matrix(text), 2)
    img = np.where(m, 0, 255).astype(np.uint8)
    img = cv2.resize(img, None, fx=px, fy=px, interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _page() -> bytes:
    """Return the viewer page."""
    return resources.files("calypso").joinpath("web/index.html").read_bytes()


def camera_with_outline(
    frame: np.ndarray, corners: np.ndarray | None, width: int = 960
) -> np.ndarray:
    """Return a reduced camera picture with the detected outline and its four corners."""
    scale = width / frame.shape[1]
    img = shrink(frame, (width, round(frame.shape[0] * scale)))
    if corners is not None:
        q = np.int32(np.round(np.float32(corners) * scale))
        cv2.polylines(img, [q], True, OUTLINE, 3, cv2.LINE_AA)
        for x, y in q.tolist():
            cv2.rectangle(img, (x - 7, y - 7), (x + 7, y + 7), (255, 255, 255), -1)
            cv2.rectangle(img, (x - 7, y - 7), (x + 7, y + 7), OUTLINE, 3)
    return img


class _Server(ThreadingHTTPServer):
    """HTTP server with one thread per viewer, so a slow viewer cannot block the others."""

    daemon_threads = True
    request_queue_size = 64  # Increase the backlog to accommodate viewers connecting together


class BoardServer:
    """HTTP server for the latest board. The pipeline thread calls publish()."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8000,
        quality: int = 93,
        certfile: str | None = None,
        keyfile: str | None = None,
        history=None,
    ):
        """Create the server. A certificate enables HTTPS, which browsers require for VR."""
        self.quality = quality
        self.history = history
        self.poll_timeout = 2.0  # long-poll wait before "no new frame" (204)
        self._cond = threading.Condition()
        self._img: np.ndarray | None = None
        self._seq = 0
        self._meta: dict = {}
        self._jpeg: tuple[int, dict[int, bytes]] = (
            0,
            {},
        )  # Frame sequence and encoded JPEGs by size
        self._camera: np.ndarray | None = None
        self._camera_asked = -1e9  # Last time a viewer requested the camera image
        self._encode_lock = threading.Lock()
        self.camera: int | str | None = None  # Active camera, or None when selection is unavailable
        self.wanted_camera: int | None = None  # Pending camera selection for the pipeline thread
        self._stopping = False
        self.clients = 0
        handler = type("Handler", (_Handler,), {"server_ref": self})
        self.httpd = _Server((host, port), handler)
        self.scheme = "http"
        if certfile:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile, keyfile)
            # Run the TLS handshake in the connection thread so idle browser connections
            # cannot block the accept loop.
            self.httpd.socket = ctx.wrap_socket(
                self.httpd.socket, server_side=True, do_handshake_on_connect=False
            )
            self.scheme = "https"
        self.port = self.httpd.server_address[1]
        self._thread = threading.Thread(
            target=self.httpd.serve_forever, name="calypso-serve", daemon=True
        )

    @property
    def url(self) -> str:
        """Return the address for other devices."""
        host = self.httpd.server_address[0]
        host = lan_ip() if host in ("0.0.0.0", "") else host
        return f"{self.scheme}://{host}:{self.port}/"

    def start(self) -> BoardServer:
        """Start the server thread."""
        self._thread.start()
        return self

    def stop(self) -> None:
        """Release all waiting viewers and close the server."""
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=2)

    # Pipeline interface
    def publish(
        self,
        img: np.ndarray,
        t_capture: float | None = None,
        camera: np.ndarray | None = None,
        corners: np.ndarray | None = None,
        **meta,
    ) -> int:
        """Store a copy of the board and return its sequence number.

        `t_capture` is time.time() when the camera frame was read. `camera` and `corners` are the
        frame and the outline for a VR recording.
        """
        copy = np.array(img, copy=True)
        small = None
        if camera is not None and time.monotonic() - self._camera_asked < 2:
            small = camera_with_outline(camera, corners)
        with self._cond:
            self._img, self._camera = copy, small
            self._seq += 1
            self._meta = {"t": (time.time() if t_capture is None else t_capture) * 1000.0, **meta}
            self._cond.notify_all()
            return self._seq

    # HTTP handlers
    def wait_frame(
        self, after: int, timeout: float | None = None, small: int = 0
    ) -> tuple[int, bytes, dict] | None:
        """Return (seq, jpeg, meta) for the first frame after `after`, or None after the timeout.

        `small` selects a reduced file for a slow connection: 1 for about half of the bytes and 2
        for about a quarter.
        """
        deadline = time.monotonic() + (self.poll_timeout if timeout is None else timeout)
        with self._cond:
            # Hold each request until a newer frame is available. The viewer waits for a reply
            # before requesting again, so stale frames do not queue.
            while (self._seq <= after or self._img is None) and not self._stopping:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._cond.wait(left)
            if self._stopping:
                return None
            seq, img, meta = self._seq, self._img, dict(self._meta)
        return seq, self._encode(seq, img, small), meta

    def _encode(self, seq: int, img: np.ndarray, small: int = 0) -> bytes:
        """Encode the board as JPEG.

        `small` is 0 for full quality, 1 for stronger compression and 2 for a reduced picture as
        well.
        """
        with self._encode_lock:  # Share the encoded image across viewers
            if self._jpeg[0] != seq:
                self._jpeg = (seq, {})
            made = self._jpeg[1]
            if small not in made:
                if small == 2:
                    img = cv2.resize(img, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
                made[small] = (
                    board_jpeg(img, self.quality)
                    if not small
                    else cv2.imencode(
                        ".jpg",
                        img,
                        [cv2.IMWRITE_JPEG_QUALITY, min(self.quality, 75 if small == 1 else 60)],
                    )[1].tobytes()
                )
            return made[small]

    def camera_jpeg(self) -> bytes | None:
        """Return the latest camera picture, or None until the frame after the first request."""
        self._camera_asked = time.monotonic()
        with self._cond:
            img = self._camera
        return (
            None
            if img is None
            else cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        )

    def choose_camera(self, index: int, timeout: float = 8.0) -> None:
        """Request another camera from the pipeline thread and wait for the result."""
        with self._cond:
            self.wanted_camera = index
            self._cond.wait_for(lambda: self.wanted_camera is None or self._stopping, timeout)

    def camera_chosen(self, spec) -> None:
        """Report the active camera to the waiting request."""
        with self._cond:
            self.camera, self.wanted_camera = spec, None
            self._cond.notify_all()

    def state(self) -> dict:
        """Return the status and the quality measurements for the details panel."""
        with self._cond:
            meta = dict(self._meta)
            seq = self._seq
        return {"seq": seq, "clients": self.clients, **meta}


class _Handler(BaseHTTPRequestHandler):
    """Request handler for one viewer connection."""

    server_ref: BoardServer
    protocol_version = "HTTP/1.1"

    def handle(self):
        """Process requests until the viewer disconnects."""
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError, ssl.SSLError):
            # End this connection if the browser disconnects or TLS negotiation fails.
            self.close_connection = True

    def log_message(self, fmt, *args):  # Suppress per-request console logging
        """Suppress the log output of individual requests."""
        pass

    def _send(self, body: bytes, ctype: str, status=HTTPStatus.OK, headers: dict | None = None):
        """Send one response. Caching is disabled so that no outdated picture is shown."""
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj):
        """Send an object as JSON."""
        self._send(json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        """Send the page, a board picture, the status, a saved board or the PDF."""
        srv = self.server_ref
        url = urlparse(self.path)
        q = parse_qs(url.query)
        try:
            if url.path in ("/", "/index.html"):
                self._send(_page(), "text/html; charset=utf-8")
            elif url.path == "/time":
                self._json({"t": time.time() * 1000.0})
            elif url.path == "/state.json":
                self._json(srv.state())
            elif url.path == "/frame.jpg":
                self._frame(
                    srv,
                    int(q.get("after", ["0"])[0]),
                    min(max(int(q.get("small", ["0"])[0]), 0), 2),
                )
            elif url.path == "/camera.jpg":
                self._camera(srv)
            elif url.path == "/cameras.json":
                self._cameras(srv)
            elif url.path == "/stream.mjpg":
                self._mjpeg(srv)
            elif srv.history is not None and url.path.startswith(("/history", "/lecture.pdf")):
                self._history(srv.history, url.path, q.get("preview") == ["1"])
            else:
                self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError):
            pass  # The viewer disconnected

    def do_POST(self):
        """Change the camera (`/camera?id=1`). Only the page on the camera computer is allowed to do
        so.
        """
        srv = self.server_ref
        url = urlparse(self.path)
        index = parse_qs(url.query).get("id", [""])[0]
        if (
            url.path != "/camera"
            or not self._on_this_computer()
            or self.headers.get("Origin") != f"{srv.scheme}://{self.headers.get('Host')}"
        ):
            self.close_connection = True  # Close the connection without reading a request body
            self._send(b"only on this computer", "text/plain", HTTPStatus.FORBIDDEN)
            return
        from .camera_id import cameras

        if srv.camera is not None and index in [str(i) for i, _ in cameras()]:
            srv.choose_camera(int(index))
        self._cameras(srv)

    def _on_this_computer(self) -> bool:
        """Return whether the request comes from this computer and uses a local host name.

        The host name check rejects web pages that reach the server under another name.
        """
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        return self.client_address[0] in ("127.0.0.1", "::1") and host in (
            "127.0.0.1",
            "localhost",
            "[::1]",
        )

    def _cameras(self, srv: BoardServer):
        """Send the list of cameras to the page on the camera computer."""
        if not self._on_this_computer():
            self._send(b"only on this computer", "text/plain", HTTPStatus.FORBIDDEN)
            return
        from .camera_id import cameras

        now = (
            srv.camera if isinstance(srv.camera, int) else None
        )  # Stream URLs may contain credentials
        self._json({"now": now, "cameras": cameras() if srv.camera is not None else []})

    def _frame(self, srv: BoardServer, after: int, small: int = 0):
        """Send the next board picture with its status, time and viewing angle in the headers."""
        srv.clients += 1
        try:
            got = srv.wait_frame(after, small=small)
        finally:
            srv.clients -= 1
        if got is None:
            self._send(b"", "image/jpeg", HTTPStatus.NO_CONTENT)
            return
        seq, jpeg, meta = got
        hdr = {
            "X-Calypso-Seq": str(seq),
            "X-Calypso-T": f"{meta.get('t', 0):.1f}",
            "Access-Control-Expose-Headers": (
                "X-Calypso-Seq, X-Calypso-T, X-Calypso-Proc, X-Calypso-Status, X-Calypso-Angle"
            ),
        }
        if "proc_ms" in meta:
            hdr["X-Calypso-Proc"] = f"{meta['proc_ms']:.1f}"
        if "status" in meta:
            hdr["X-Calypso-Status"] = str(meta["status"])
        if meta.get("angle") is not None:
            hdr["X-Calypso-Angle"] = f"{meta['angle']:.0f}"
        self._send(jpeg, "image/jpeg", headers=hdr)

    def _camera(self, srv: BoardServer):
        """Send the camera picture to the page on the camera computer."""
        if not self._on_this_computer():  # This endpoint exposes the camera view of the room
            self._send(b"only on this computer", "text/plain", HTTPStatus.FORBIDDEN)
            return
        jpeg = srv.camera_jpeg()
        self._send(jpeg or b"", "image/jpeg", HTTPStatus.OK if jpeg else HTTPStatus.NO_CONTENT)

    def _mjpeg(self, srv: BoardServer):
        """Send a continuous MJPEG stream for programs that cannot display the page."""
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        seq = 0
        srv.clients += 1
        try:
            while not srv._stopping:
                got = srv.wait_frame(seq)
                if got is None:
                    continue
                seq, jpeg, _ = got
                self.wfile.write(
                    f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                    + jpeg
                    + b"\r\n"
                )
                self.wfile.flush()
        finally:
            srv.clients -= 1
            self.close_connection = True

    def _history(self, hist, path: str, preview: bool = False):
        """Send the list of saved boards, one saved board or the PDF."""
        if path == "/history.json":
            self._json(hist.index())
        elif path == "/lecture.pdf":
            self._send(
                hist.pdf_bytes(),
                "application/pdf",
                headers={"Content-Disposition": 'attachment; filename="lecture.pdf"'},
            )
        elif path.startswith("/history/") and path.endswith(".jpg"):
            try:
                jpeg = hist.jpeg(int(path[len("/history/") : -4]), preview=preview)
            except ValueError:
                jpeg = None
            if jpeg is None:
                self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
            else:
                self._send(jpeg, "image/jpeg")
        else:
            self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
