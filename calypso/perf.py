"""Measurement of whether the computer keeps up with the camera.

Only the standard library is used, so the result is the same on every platform.
"""

from __future__ import annotations

import os
import time


class DeviceMeter:
    """Compare the number of delivered camera frames with the number of processed frames.

    Frame rate alone is misleading because webcams slow down in dim light. Skipped frames show that
    the computer is the limiting factor.
    """

    def __init__(self, every: float = 1.0):
        """Create a meter that reports a result every `every` seconds."""
        self.every = every
        self.level = ""  # Empty until measured, then Good, Busy or Struggling
        self.camera_fps = self.fps = self.frame_ms = self.cpu = 0.0
        self.slowest = ""
        self._start = None

    def update(
        self, frame_id: int, timings: dict, now: float | None = None, cpu: float | None = None
    ) -> None:
        """Record one processed frame. `frame_id` counts every frame delivered by the camera."""
        now = time.perf_counter() if now is None else now
        cpu = time.process_time() if cpu is None else cpu
        if (
            self._start is None
            or frame_id < self._start[1]
            or now - self._start[0] > 5 * self.every
        ):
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
        self.level = "Good" if kept > 0.85 else "Busy" if kept > 0.5 else "Struggling"
        self._begin(now, frame_id, cpu)

    def _begin(self, now, frame_id, cpu):
        """Start a new measurement interval."""
        self._start, self._n, self._sums = (now, frame_id, cpu), 0, {}

    def summary(self) -> str:
        """Return one line, such as "Device Good, 27 of 30 fps, 12 ms per frame"."""
        if not self.level:
            return ""
        return (
            f"Device {self.level}    {self.fps:.0f} of {self.camera_fps:.0f} fps    "
            f"{self.frame_ms:.0f} ms per frame    Calypso CPU {self.cpu:.0%}"
        )

    def advice(self) -> str:
        """Return a suggestion for a slow computer, or an empty string."""
        if self.level == "Struggling":
            return (
                f"Slowest step: {self.slowest}. Close other apps or use --width 1280 --height 720"
            )
        if self.level and self.camera_fps < 12:
            return "The camera itself is slow. Add light or try another USB port"
        return ""
