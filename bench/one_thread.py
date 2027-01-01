"""Effect of the live optimisations on a slow computer, with OpenCV limited to one thread.

    uv run python bench/one_thread.py clip.mp4

`plain` cleans every frame in sequence and searches for the board every time. `optimised` uses the
live configuration. Both receive the clip at 30 frames per second and skip the frames they miss.
"""

import sys
import time

import cv2

from calypso.pipeline import Pipeline
from calypso.settings import load

SECONDS = 8


def run(frames, plain: bool) -> str:
    """Process the clip for a fixed time and return one line with the results."""
    p = Pipeline(load("classroom"))
    for _ in range(8):
        p.process(frames[0])
    if plain:
        p._sample_dt = p.stable.sample_dt = 0
        p._still.check = lambda frame: False
    cpu, start, n = time.process_time(), time.perf_counter(), 0
    while time.perf_counter() - start < SECONDS:
        k = int((time.perf_counter() - start) * 30)
        frame = frames[k // 3 % len(frames)]
        if plain:
            p.stable.sample_dt = 0
            p.process(frame, now=time.perf_counter())  # Disable worker threads
        else:
            p.process(frame)
        n += 1
        time.sleep(max(0, start + (k + 1) / 30 - time.perf_counter()))
    cpu = time.process_time() - cpu
    p.close()
    return (
        f"{'plain' if plain else 'optimised':<9} {n / SECONDS:5.1f} frames/s, "
        f"{1000 * cpu / n:3.0f} ms of processor time a frame"
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    clip = cv2.VideoCapture(sys.argv[1])
    clip.set(cv2.CAP_PROP_POS_FRAMES, 120)
    frames = [f for i in range(300) for ok, f in [clip.read()] if ok and i % 3 == 0]
    for _ in range(3):
        print(run(frames, True), run(frames, False), sep="\n")
