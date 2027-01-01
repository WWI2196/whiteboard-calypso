"""Frame sources: cameras, network streams, video files and still images.

A live source runs in its own thread and always returns the latest frame. Slow processing skips
frames and does not build up a queue, so the delay stays constant. The thread reconnects after about
two seconds without a frame. It is adapted from the Stream class of clemuuuu/Whiteboard_scanner
(MIT).

Video files are read frame by frame by default, so a recorded clip gives the same result in every
run.
"""

from __future__ import annotations

import platform
import threading
import time
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

PERMISSION_HINT = (
    "No frames from the camera. On macOS, allow camera access for the app you run Calypso "
    "from: System Settings > Privacy & Security > Camera > turn on Terminal / VS Code, then "
    "quit and reopen that app. Also check no other app (Zoom, FaceTime) is using the camera, "
    "or try another index with --source 1."
)


class LiveCamera:
    """A camera or network stream that always returns the latest frame.

    A separate thread reads the frames while the previous one is processed.
    """

    is_live = True

    def __init__(self, spec: int | str, width: int = 1920, height: int = 1080, fps: int = 30):
        """Open a camera number or a stream address and start the capture thread."""
        self.spec = spec
        self.size = (width, height)
        self.fps_req = fps
        self._generation = 0
        self.connection = None
        self.cap = self._open()
        self.frame: np.ndarray | None = None
        self.frame_id = 0
        self.t_frame = 0.0
        self.fps = 0.0
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="calypso-capture", daemon=True)
        self._thread.start()

    def _open(self):
        """Open the camera and request the configured resolution and frame rate."""
        from .camera_id import Device, identify

        windows = isinstance(self.spec, int) and platform.system() == "Windows"
        before = identify(self.spec)
        directshow = identify(self.spec, "DSHOW") if windows else None
        cap = cv2.VideoCapture(self.spec)
        backend = cap.getBackendName() if cap.isOpened() else ""
        device = directshow if windows and backend == "DSHOW" else before
        supported = ("MSMF", "DSHOW") if windows else ("AVFOUNDATION", "V4L2")
        if device.key and (backend not in supported or device != identify(self.spec, backend)):
            device = Device(f"Camera {self.spec}")
        self._generation += 1
        self._opened = (self._generation, device)
        if isinstance(self.spec, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
            cap.set(cv2.CAP_PROP_FPS, self.fps_req)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self):
        """Read frames continuously and keep the latest one."""
        failures, last = 0, time.monotonic()
        while self._running:
            ok = self.cap.grab()
            f = None
            if ok:
                ok, f = self.cap.retrieve()
            if not ok or f is None:
                failures += 1
                # Retry the connection after about two seconds without a frame.
                if failures >= 40:
                    self.cap.release()
                    time.sleep(0.5)
                    self.cap = self._open()
                    failures = 0
                time.sleep(0.05)
                continue
            failures = 0
            now = time.monotonic()
            dt = now - last
            last = now
            # Publish the latest frame under the lock so readers get a consistent snapshot.
            with self._lock:
                self.connection = self._opened
                self.frame = f
                self.frame_id += 1
                self.t_frame = now
                if dt > 0:
                    self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1.0 / dt

    def read(self) -> tuple[np.ndarray | None, int]:
        """Return the latest frame and its number. The number changes only with a new frame."""
        with self._lock:
            return self.frame, self.frame_id

    def snapshot(self):
        """Return the latest frame with the camera identity and connection it belongs to."""
        with self._lock:
            return self.frame, self.frame_id, self.connection

    def age(self) -> float:
        """Return the time since the latest frame in seconds."""
        return time.monotonic() - self.t_frame if self.t_frame else float("inf")

    def wait_first(self, timeout: float = 4.0) -> None:
        """Wait for the first frame. Close the camera and raise an error if none arrives."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.frame is not None:
                return
            time.sleep(0.05)
        self.release()
        hint = (
            PERMISSION_HINT
            if platform.system() == "Darwin"
            else "No frames from the camera. Check it is connected and not used by another app, "
            "or try another index with --source 1."
        )
        raise SystemExit(hint)

    def release(self):
        """Stop the capture thread and close the camera."""
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


class VideoFile:
    """A recorded clip, read frame by frame or at its original speed.

    With `realtime`, frames are skipped when processing is slower than the video.
    """

    is_live = False

    def __init__(self, path: str, realtime: bool = False, loop: bool = False):
        """Open a video file."""
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.realtime, self.loop = realtime, loop
        self.frame_id = 0
        self._t0 = None

    def read(self) -> tuple[np.ndarray | None, int]:
        """Return the next frame and its number, or (None, -1) at the end."""
        if self.realtime:
            now = time.monotonic()
            if self._t0 is None:
                self._t0 = now
            target = int((now - self._t0) * self.fps)
            while self.frame_id < target - 1:  # Skip frames when processing falls behind
                if not self.cap.grab():
                    break
                self.frame_id += 1
        ok, f = self.cap.read()
        if not ok:
            if self.loop:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._t0, self.frame_id = None, 0
                ok, f = self.cap.read()
            if not ok:
                return None, -1
        self.frame_id += 1
        return f, self.frame_id

    def release(self):
        """Close the file."""
        self.cap.release()


class StillImage:
    """A photo that is used in the same way as a camera."""

    is_live = False
    fps = 0.0

    def __init__(self, path: str):
        """Read the photo."""
        self.img = cv2.imread(path)
        if self.img is None:
            raise SystemExit(f"Could not read image {path}")
        self.frame_id = 1

    def read(self):
        """Return the photo."""
        return self.img, self.frame_id

    def release(self):
        """Do nothing. A photo holds no resources."""
        pass


def open_source(
    spec: str, width: int = 1920, height: int = 1080, realtime: bool = True, loop: bool = False
):
    """Open a frame source from its description.

    A number selects a camera, a path opens an image or a video, and an address opens a stream. Any
    other text selects the camera whose name contains it, such as "realsense" or "macbook".
    """
    if spec.isdigit():
        cam = LiveCamera(int(spec), width, height)
        cam.wait_first()
        return cam
    p = Path(spec)
    if p.suffix.lower() in IMAGE_EXT:
        return StillImage(spec)
    if p.exists():
        return VideoFile(spec, realtime=realtime, loop=loop)
    if "://" not in spec:
        from .camera_id import cameras, find_camera

        index = find_camera(spec)
        if index is None:
            names = ", ".join(name for _, name in cameras()) or "none found"
            raise SystemExit(f"No file and no camera called {spec}. Cameras: {names}")
        return open_source(str(index), width, height)
    # Network streams use the same capture thread as local cameras.
    cam = LiveCamera(spec, width, height)
    cam.wait_first(timeout=10.0)
    return cam
