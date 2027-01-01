"""Speed of every stage with the C++ core and in pure Python, on a rendered 1920x1080 frame.

    uv run python bench/speed.py            # writes bench/speed.md

The script starts itself once per backend, because the backend is selected on import.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))


def measure() -> dict:
    """Return the duration of every stage in milliseconds."""
    import cv2
    import numpy as np

    from calypso.detect import BoardFinder, find_board_edges
    from calypso.enhance import Cleaner, SensorStack, StrokeHistory
    from calypso.native import BACKEND, kernels
    from calypso.occlusion import StableBoard
    from calypso.pipeline import Pipeline
    from calypso.quality import measure as board_quality
    from calypso.settings import load
    from calypso.track import warp_board
    from scenes import BOARD_H, BOARD_W, MARGIN, MARKER, QUAD_30, render

    def t(fn, n=40):
        """Return the mean duration of a call in milliseconds, from the fastest of three rounds."""
        for _ in range(3):
            fn()
        best = []
        for _ in range(3):  # Use the fastest of three rounds to reduce scheduler noise
            s = time.perf_counter()
            for _ in range(n):
                fn()
            best.append((time.perf_counter() - s) / n * 1000)
        return min(best)

    sc = render(QUAD_30, markers=False)
    scm = render(QUAD_30)
    board = warp_board(sc.frame, sc.corners, (1600, 1200))
    gray = cv2.GaussianBlur(cv2.cvtColor(sc.frame, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(
        np.float32
    )
    rough = (sc.corners + 3).astype(np.float32)
    cleaner = Cleaner("colour")
    clean = cleaner(board)
    sb = StableBoard()
    sb.update(clean, board, now=0.0)
    out = {"backend": BACKEND}
    out["Find board: edges (1080p)"] = t(lambda: find_board_edges(sc.frame))
    out["Find board: markers + board model"] = t(
        lambda: BoardFinder("aruco", __import__("scenes").MODEL).find(scm.frame)
    )
    out["  edge snapping (refine_quad)"] = t(lambda: kernels.refine_quad(gray, rough, 9, 60, 8.0))
    out["Clean, scan (1600x1200)"] = t(lambda: cleaner(board, preset="scan"))
    out["Clean, colour (1600x1200)"] = t(lambda: cleaner(board, preset="colour"))
    out["Clean, dark mode"] = t(lambda: cleaner(board, preset="dark"))
    from calypso.enhance import board_lighting

    alpha = kernels.ink_alpha(cv2.divide(board, board_lighting(board), scale=255), 0.7)
    out["  ink gating (hysteresis)"] = t(lambda: kernels.hysteresis(alpha, 17, 34))
    times = iter(np.arange(1, 1000) * 0.2)
    out["Person removal (StableBoard sample)"] = t(lambda: sb.update(clean, board, now=next(times)))
    s = load("classroom")
    s.board.size_cm, s.board.marker_cm, s.board.margin_cm = f"{BOARD_W}x{BOARD_H}", MARKER, MARGIN
    pipe = Pipeline(s.validate())
    frames = [
        render(QUAD_30, seed=k, people=[(700 + 30 * k, 900, 170, 330)]).frame for k in range(6)
    ]
    k = iter(range(10_000))
    out["Whole frame (markers, clean, person removal)"] = t(
        lambda: pipe.process(frames[(i := next(k)) % 6], now=i / 30), n=24
    )
    from calypso.occlusion import ghost_overlay

    mask = np.zeros(board.shape[:2], bool)
    cv2.ellipse(mask.view(np.uint8), (700, 900), (220, 420), 0, 0, 360, 1, -1)
    out["  translucent presenter"] = t(
        lambda: ghost_overlay(clean, board, mask, strength=0.16, outline=None)
    )
    for label, preset in (("no markers (edges)", "classroom"), ("far mode, no markers", "far")):
        s2 = load(preset)
        s2.detect.method = "edges"
        p2 = Pipeline(s2.validate())
        fr2 = [
            render(QUAD_30, markers=False, seed=j, people=[(500 + 25 * j, 900, 170, 330)]).frame
            for j in range(12)
        ]
        k2 = iter(range(10_000))
        out[f"Whole frame, {label}, person walking"] = t(
            lambda p=p2, fr=fr2, k=k2: p.process(fr[(i := next(k)) % 12], now=i / 30), n=24
        )
    # One sampled small-board update, including alignment and enlargement.
    sheet = cv2.resize(board, (300, 200), interpolation=cv2.INTER_AREA)
    sheet = cv2.copyMakeBorder(sheet, 20, 20, 20, 20, cv2.BORDER_REPLICATE)
    corners = np.float32([[20, 20], [319, 20], [319, 219], [20, 219]])
    history = StrokeHistory()
    burst = SensorStack(8, tol=1, rolling=True)
    for _ in range(8):
        burst.add(sheet, corners)

    def scan_sheet():
        burst.add(sheet, corners)
        raw = warp_board(burst.float_mean(), corners - burst.origin, (300, 200), cv2.INTER_CUBIC)
        cleaner.quality = board_quality(raw, corners)
        scan = cleaner.scan_small(raw, (300, 200), output_size=(600, 400))
        return cv2.resize(
            history.update(scan, corners), (1600, 1064), interpolation=cv2.INTER_CUBIC
        )

    out["Align and scan a 300 × 200 sheet (one update)"] = t(scan_sheet)
    return out


def main():
    """Measure both backends and write the table."""
    if "--json" in sys.argv:
        print(json.dumps(measure()))
        return
    res = {}
    for mode, env in (("c++", {}), ("python", {"CALYPSO_PURE_PYTHON": "1"})):
        p = subprocess.run(
            [sys.executable, __file__, "--json"],
            capture_output=True,
            text=True,
            env={**os.environ, **env},
            check=True,
        )
        res[mode] = json.loads(p.stdout.strip().splitlines()[-1])
    if res["c++"]["backend"] != "c++":
        print("warning: the C++ core is not built, both columns are pure Python")
    rows = [k for k in res["c++"] if k != "backend"]
    lines = [
        f"Machine: {platform.machine()} {platform.system()}, Python {platform.python_version()}",
        "",
        "| Stage | C++ core (ms) | Pure Python (ms) | Speed-up |",
        "|---|---:|---:|---:|",
    ]
    for k in rows:
        a, b = res["c++"][k], res["python"][k]
        lines.append(f"| {k} | {a:.1f} | {b:.1f} | {b / a:.1f}x |")
    text = "\n".join(lines)
    print(text)
    (HERE / "speed.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
