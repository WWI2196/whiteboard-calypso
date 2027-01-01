"""Duration of every processing stage.

    uv run python bench/profile.py          # writes bench/profile.md

A person walks across the board in a 1080p scene at 30 frames per second. The cases are markers, no
markers and far mode, each with the C++ core and in pure Python.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))
STAGES = ("monitor", "detect", "warp", "clean", "occlusion", "total")


def measure(mode: str, n: int = 150) -> dict:
    """Return the mean duration of every stage and the longest frame for one case."""
    from calypso.native import BACKEND
    from calypso.pipeline import Pipeline
    from calypso.settings import load
    from scenes import BOARD_H, BOARD_W, MARGIN, MARKER, QUAD_30, render

    s = load("far" if mode == "far" else "classroom")
    if mode == "markers":
        s.board.size_cm, s.board.marker_cm, s.board.margin_cm = (
            f"{BOARD_W}x{BOARD_H}",
            MARKER,
            MARGIN,
        )
    else:
        s.detect.method = "edges"
    pipe = Pipeline(s.validate())
    frames = [
        render(
            QUAD_30, markers=mode == "markers", seed=k, people=[(500 + 25 * k, 900, 170, 330)]
        ).frame
        for k in range(24)
    ]
    # Warm the pipeline before recording steady-state timings.
    for i in range(30):
        pipe.process(frames[i % 24], now=i / 30)
    tot = dict.fromkeys(STAGES, 0.0)
    worst = 0.0
    for i in range(30, 30 + n):
        r = pipe.process(frames[i % 24], now=i / 30)
        for k in STAGES:
            tot[k] += r.timings.get(k, 0.0)
        worst = max(worst, r.timings.get("total", 0.0))
    return {"backend": BACKEND, **{k: v / n for k, v in tot.items()}, "worst": worst}


def main():
    """Measure both backends and write the report."""
    if "--json" in sys.argv:
        print(json.dumps({m: measure(m) for m in ("markers", "edges", "far")}))
        return
    res = {}
    for mode, env in (("C++", {}), ("Python", {"CALYPSO_PURE_PYTHON": "1"})):
        p = subprocess.run(
            [sys.executable, __file__, "--json"],
            capture_output=True,
            text=True,
            env={**os.environ, **env},
            check=True,
        )
        res[mode] = json.loads(p.stdout.strip().splitlines()[-1])
    import platform

    lines = [
        f"Machine: {platform.machine()} {platform.system()}, Python {platform.python_version()}. "
        "Mean ms per frame over 150 frames, person walking; worst = slowest frame.",
        "",
        "| Case | Backend | " + " | ".join(STAGES) + " | worst |",
        "|---|---|" + "---:|" * (len(STAGES) + 1),
    ]
    for case in ("markers", "edges", "far"):
        for b in ("C++", "Python"):
            r = res[b][case]
            lines.append(
                f"| {case} | {b} | "
                + " | ".join(f"{r[k]:.1f}" for k in STAGES)
                + f" | {r['worst']:.1f} |"
            )
    text = "\n".join(lines)
    print(text)
    (HERE / "profile.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
