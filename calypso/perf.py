"""Is this computer keeping up with the camera? Standard library only, so it is the same on
Windows, macOS and Linux."""

from __future__ import annotations

import os
import time


class DeviceMeter:
    """Compares the frames the camera delivered with the frames Calypso processed.

    Frame rate alone misleads: webcams slow down by themselves in dim light. Only skipped
    frames mean that the computer is too slow.
    """

    def __init__(self, every: float = 1.0):
        """every: seconds between two results."""
        self.every = every
        self.level = ""  # Empty until measured, then Good, Busy or Struggling
        self.camera_fps = self.fps = self.frame_ms = self.cpu = 0.0
        self.slowest = ""
        self._start = None

    def update(
        self, frame_id: int, timings: dict, now: float | None = None, cpu: float | None = None
    ) -> None:
        """Call once per processed frame. `frame_id` counts every frame the camera delivered."""
        now = time.perf_counter() if now is None else now
        cpu = time.process_time() if cpu is None else cpu
        if self._start is None or frame_id < self._start[1] or now - self._start[0] > 5 * self.every:
            self._begin(now, frame_id, cpu)  # Reset after startup, reconnection or a pause
            return
        self._n += 1
        for name, ms in timings.items():
            self._sums[name] = self._sums.get(name, 0.0) + ms
        dt = now - self._start[0]
        if dt < self.every:
            return
        self.camera_fps, self.fps = (frame_id - self._start[1]) / dt, self._n / dt
        self.cpu = min(1.0, (cpu - self._start[2]) / dt / (os.cpu_count() or 1))
        self.frame_ms = self._sums.pop("total", 0.0) / self._n
        self.slowest = max(self._sums, key=self._sums.get) if self._sums else ""
        kept = self.fps / max(self.camera_fps, 1e-6)
        self.level = "Good" if kept > .85 else "Busy" if kept > .5 else "Struggling"
        self._begin(now, frame_id, cpu)

    def _begin(self, now, frame_id, cpu):
        """Start counting again."""
        self._start, self._n, self._sums = (now, frame_id, cpu), 0, {}

    def summary(self) -> str:
        """One line, for example: Device Good, 27 of 30 fps, 12 ms per frame."""
        if not self.level:
            return ""
        return (
            f"Device {self.level}    {self.fps:.0f} of {self.camera_fps:.0f} fps    "
            f"{self.frame_ms:.0f} ms per frame    Calypso CPU {self.cpu:.0%}"
        )

    def advice(self) -> str:
        """What to do about it, or an empty string."""
        if self.level == "Struggling":
            return f"Slowest step: {self.slowest}. Close other apps or use --width 1280 --height 720"
        if self.level and self.camera_fps < 12:
            return "The camera itself is slow. Add light or try another USB port"
        return ""
