"""Single-user loopback preview for Docker Desktop. Camera access stays in the browser."""

import argparse
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib import resources

import cv2
import numpy as np

from .pipeline import Pipeline
from .settings import load


class PreviewServer(HTTPServer):
    """Process one frame at a time. A new capture session starts with an empty board."""

    pipeline = None
    session = None

    def process(self, session, frame):
        """Run the pipeline on one picture. A new session or picture size starts a new pipeline."""
        key = (session, frame.shape)
        if self.session != key:
            self.clear()
            settings = load("vr")
            settings.history.enabled = False
            self.pipeline = Pipeline(settings)
            self.session = key
        return self.pipeline.process(frame)

    def clear(self):
        """Close the pipeline."""
        if self.pipeline:
            self.pipeline.close()
        self.pipeline = self.session = None

    def server_close(self):
        """Close the pipeline together with the server."""
        self.clear()
        super().server_close()


class PreviewHandler(BaseHTTPRequestHandler):
    """Answers the page that uses the camera of the browser."""

    # Release the processing thread when the camera tab stops sending frames.
    timeout = 5

    def log_message(self, *args):
        """Print nothing for each request."""
        pass

    def reply(self, status, data=b"", mime="text/plain", state=None):
        """Send one answer."""
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")
        if state:
            self.send_header("X-Board-State", state)
        self.end_headers()
        if data:
            self.wfile.write(data)

    def do_GET(self):
        """Send the page."""
        if self.path == "/health":
            return self.reply(200, b"ok")
        if self.path != "/":
            return self.reply(404)
        html = resources.files("calypso").joinpath("web/camera.html").read_bytes()
        self.reply(200, html, "text/html; charset=utf-8")

    def do_POST(self):
        """Take one camera picture from the page and send the clean board back."""
        host = self.headers.get("Host", "")
        session = self.headers.get("X-Capture", "")
        if (not re.fullmatch(r"(localhost|127\.0\.0\.1)(:[0-9]{1,5})?", host)
                or self.headers.get("Origin") != "http://" + host
                or not re.fullmatch(r"[0-9a-f-]{36}", session)):
            return self.reply(403)
        if self.path == "/stop":
            if self.server.session and self.server.session[0] == session:
                self.server.clear()
            return self.reply(204)
        if self.path != "/frame":
            return self.reply(404)
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,8}", length) or not 0 < int(length) <= 8_000_000:
            return self.reply(413)
        if self.headers.get_content_type() != "image/jpeg":
            return self.reply(415)
        data = self.rfile.read(int(length))
        if not data.startswith(b"\xff\xd8"):
            return self.reply(400)
        try:
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            return self.reply(400)
        if frame is None or min(frame.shape[:2]) < 120 or max(frame.shape[:2]) > 3840:
            return self.reply(400)
        result = self.server.process(session, frame)
        if result.board_view is None:
            return self.reply(204, state=result.status)
        ok, jpg = cv2.imencode(".jpg", result.board_view, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return self.reply(500)
        self.reply(200, jpg.tobytes(), "image/jpeg", result.status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    with PreviewServer((args.host, 8000), PreviewHandler) as server:
        print("Open http://localhost:8000 to start the camera.")
        server.serve_forever()
