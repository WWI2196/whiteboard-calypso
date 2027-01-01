"""Recording of the camera view and the clean board, side by side in one video.

A separate thread composes and writes the video so that the live view does not wait for the disk.
The video follows the clock: a slow moment repeats a picture, and playback keeps the correct speed.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

PANEL = (1280, 720)


def videos_folder() -> Path:
    """Return the user's video folder, including a folder that Windows has relocated."""
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders",
            ) as key:
                return Path(os.path.expandvars(winreg.QueryValueEx(key, "My Video")[0]))
        except OSError:
            pass
    return Path.home() / ("Movies" if sys.platform == "darwin" else "Videos")


def _open(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """Open the output file for writing."""
    # Try the Windows Media Foundation H.264 encoder on Windows.
    # Otherwise, use MPEG-4.
    if sys.platform == "win32":
        out = cv2.VideoWriter(str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, size)
        if out.isOpened():
            return out
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def _panel(img: np.ndarray, paper: int) -> np.ndarray:
    """Fit a picture into one half of the video."""
    w, h = PANEL
    k = min(w / img.shape[1], h / img.shape[0])
    small = cv2.resize(
        img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA
    )
    out = np.full((h, w, 3), paper, np.uint8)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    out[y : y + small.shape[0], x : x + small.shape[1]] = small
    return out


def side_by_side(camera: np.ndarray, corners, board: np.ndarray | None) -> np.ndarray:
    """Compose the camera view with its board outline and the clean board."""
    left = _panel(camera, 30)
    if corners is not None:
        k = min(PANEL[0] / camera.shape[1], PANEL[1] / camera.shape[0])
        shift = [(PANEL[0] - camera.shape[1] * k) / 2, (PANEL[1] - camera.shape[0] * k) / 2]
        cv2.polylines(
            left,
            [np.int32(np.round(np.asarray(corners) * k + shift))],
            True,
            (201, 227, 126),
            2,
            cv2.LINE_AA,
        )
    right = np.full_like(left, 235) if board is None else _panel(board, 235)
    return np.hstack((left, right))


class Recorder:
    """Write the camera view and the clean board to a video from a separate thread."""

    def __init__(self, folder: Path, fps: float = 20.0):  # about 150 MB a minute on Windows
        """Create a file named after the current date and time."""
        self.path = Path(folder) / f"Calypso-{time.strftime('%Y%m%d-%H%M%S')}.mp4"
        self.fps, self.error, self.frames = fps, None, 0
        self._latest, self._first, self._stop = None, None, threading.Event()
        self._started, self._stopped = time.monotonic(), float("inf")
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    @property
    def seconds(self) -> int:
        """Return the length of the recording in seconds."""
        return int(time.monotonic() - self._started)

    def add(self, camera: np.ndarray, corners, board: np.ndarray | None) -> None:
        """Replace the picture to record next. The call returns immediately."""
        self._first = self._first or time.monotonic()  # Allow time for encoder startup
        self._latest = camera, None if corners is None else np.array(corners), board

    def stop(self) -> Path | None:
        """Finish the file and return its path, or None if nothing was written."""
        self._stopped = time.monotonic()
        self._stop.set()
        self._thread.join()
        return self.path if self.frames and self.error is None else None

    def _run(self):
        """Write the latest picture at a constant rate and repeat it when necessary."""
        out = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            out = _open(self.path, self.fps, (2 * PANEL[0], PANEL[1]))
            if not out.isOpened():
                raise OSError(f"cannot write {self.path}")
            drawn = picture = None
            while True:
                last, latest = self._stop.is_set(), self._latest
                if latest is not None:
                    if latest is not drawn:
                        drawn, picture = latest, side_by_side(*latest)
                    # A slow encoder may still be writing after the stop. Do not extend the video.
                    while (
                        self.frames
                        <= (min(time.monotonic(), self._stopped) - self._first) * self.fps
                    ):
                        out.write(picture)
                        self.frames += 1
                if last:
                    break
                self._stop.wait(0.5 / self.fps)
        except (OSError, cv2.error) as exc:
            self.error = exc
        finally:
            if out is not None:
                out.release()
