"""Robustness of board detection on difficult rendered scenes.

    uv run python bench/stress.py         # writes bench/stress.md

1. Selected scenes: steep angle, pale wall and people in front of corners.
2. 40 random scenes: 0 to 60 degrees, different wall brightness and people.
3. Distant boards of decreasing size, in normal and far mode.
4. Furnished rooms, with and without the board likeness measure.
5. Low light, motion blur and a dim room with a person who walks in.

The error is the largest corner error in pixels. A detection is correct below 15 px, which is 1.5%
of the board width at 1080p.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))

from calypso.detect import BoardFinder  # noqa: E402
from scenes import (  # noqa: E402
    MODEL,
    PERSON_CORNER,
    QUAD_30,
    QUAD_55,
    TWO_PEOPLE,
    busy_room,  # noqa: E402
    corner_error,
    render,
)

FINDERS = {
    "Edges (no markers)": lambda: BoardFinder("edges"),
    "Markers, all 4 needed": lambda: BoardFinder("aruco"),
    "Markers + board model": lambda: BoardFinder("aruco", MODEL),
    "Auto (Calypso default)": lambda: BoardFinder("auto", MODEL),
}


def run_finder(name, sc):
    """Return the corner error of one search, or None if nothing was found."""
    det = FINDERS[name]().find(sc.frame)
    if det is None:
        return None
    if name == "Markers, all 4 needed":  # Without a board model, use the outer marker corners
        import cv2

        q = 20
        ref = cv2.perspectiveTransform(
            np.float32([[q, q], [1200 - q, q], [1200 - q, 900 - q], [q, 900 - q]]).reshape(
                -1, 1, 2
            ),
            sc.H,
        ).reshape(4, 2)
        return corner_error(det.corners, ref)
    return corner_error(det.corners, sc.corners)


def fmt(e):
    """Format a corner error."""
    return "FAIL" if e is None or e > 15 else f"{e:.1f} px"


def sweep_with_tracking(n_scenes: int = 40, frames_with_person: int = 30):
    """Compare the finder with the tracker when a person walks in front of a visible board.

    The random scenes are used without markers and always include a person. The tracker locks on the
    clear view first. The finder processes only the frames with the person.
    """
    from calypso.track import Tracker

    rng = np.random.default_rng(7)
    alone = tracked = 0
    for k in range(n_scenes):
        cx, cy = rng.uniform(800, 1100), rng.uniform(480, 600)
        ang = rng.uniform(0, 60)
        wq = 520 * np.cos(np.radians(ang))
        hq = rng.uniform(330, 420)
        tilt = rng.uniform(0.0, 0.25) * hq
        quad = [
            [cx - wq, cy - hq + tilt],
            [cx + wq, cy - hq - tilt],
            [cx + wq, cy + hq + tilt],
            [cx - wq, cy + hq - tilt],
        ]
        wall = int(rng.choice([60, 90, 140, 200]))
        person = [(rng.uniform(450, 900), 900, rng.uniform(150, 260), rng.uniform(300, 420))]
        clear = render(quad, wall=wall, markers=False, seed=k)
        busy = render(quad, wall=wall, markers=False, people=person, seed=k)
        finder, t = BoardFinder("edges"), Tracker()
        for _ in range(3):
            d = finder.find(clear.frame, prior=t.corners)
            t.update(d.corners if d else None)
        d = BoardFinder("edges").find(busy.frame)
        alone += d is not None and corner_error(d.corners, busy.corners) < 15
        for _ in range(frames_with_person):
            d = finder.find(busy.frame, prior=t.corners)
            t.update(d.corners if d else None)
        tracked += t.corners is not None and corner_error(t.corners, busy.corners) < 15
    return [
        "",
        f"### A person walks in after the board was found ({n_scenes} scenes, edges only)",
        "",
        f"Lock on a clear view, then {frames_with_person} frames with a person in front.",
        "",
        "| | Board correct after the person walks in |",
        "|---|---:|",
        f"| Finder alone (no history) | {alone}/{n_scenes} |",
        f"| Finder + tracker (fixed camera) | {tracked}/{n_scenes} |",
    ]


def busy_rooms(n: int = 60):
    """Evaluate furnished rooms with and without the board likeness measure."""
    import calypso.detect.edges as E

    orig, rows = E.board_likeness, []
    for label, fn in (
        ("Edges, without board-likeness", lambda *a, **k: 1.0),
        ("Edges (Calypso)", orig),
    ):
        E.board_likeness = fn
        ok = 0
        for k in range(n):
            q, items, wall = busy_room(500 + k)
            sc = render(q, markers=False, clutter=items, wall=wall, seed=k)
            d = BoardFinder("edges").find(sc.frame)
            ok += d is not None and corner_error(d.corners, sc.corners) < 15
        rows.append(f"| {label} | {ok}/{n} |")
    E.board_likeness = orig
    return [
        "",
        f"### Busy rooms: {n} random rooms with 2-4 look-alike objects (no markers)",
        "",
        "| Finder | Found within 15 px |",
        "|---|---:|",
        *rows,
    ]


HARD = {
    "Busy room": {},
    "Low light (exposure 0.35, noise 8)": dict(exposure=0.35, noise=8),
    "Very low light (exposure 0.2, noise 10)": dict(exposure=0.2, noise=10),
    "Motion blur 15 px": dict(motion_blur=15),
    "Motion blur 30 px": dict(motion_blur=30),
}


def hard_conditions(n: int = 30):
    """Evaluate low light and motion blur."""
    finders = {
        "Edges": lambda: BoardFinder("edges"),
        "Markers + model": lambda: BoardFinder("aruco", MODEL),
        "Auto": lambda: BoardFinder("auto", MODEL),
    }
    out = [
        "",
        f"### Hard conditions, busy rooms ({n} scenes each, single frames)",
        "",
        "| Condition | " + " | ".join(finders) + " |",
        "|---|" + "---:|" * len(finders),
    ]
    for label, kw in HARD.items():
        ok = dict.fromkeys(finders, 0)
        for k in range(n):
            q, items, wall = busy_room(700 + k)
            for f, make in finders.items():
                sc = render(q, markers=f != "Edges", clutter=items, wall=wall, seed=k, **kw)
                d = make().find(sc.frame)
                ok[f] += d is not None and corner_error(d.corners, sc.corners) < 15
        out.append(f"| {label} | " + " | ".join(f"{ok[f]}/{n}" for f in finders) + " |")
    return out


def dim_room_walk_in(n: int = 30):
    """Lock on a clear board in a dim furnished room, then add a person in front."""
    from calypso.track import Tracker

    alone = tracked = 0
    for k in range(n):
        q, items, wall = busy_room(700 + k)
        kw = dict(markers=False, clutter=items, wall=wall, exposure=0.35, noise=8)
        clear = render(q, seed=k, **kw)
        finder, t = BoardFinder("edges"), Tracker()
        for _ in range(3):
            d = finder.find(clear.frame, prior=t.corners)
            t.update(d.corners if d else None)
        for j in range(30):
            sc = render(
                q, seed=100 + j, people=[(q[3][0] - 200 + 15 * j, q[3][1] + 120, 150, 300)], **kw
            )
            d = finder.find(sc.frame, prior=t.corners)
            t.update(d.corners if d else None)
        tracked += t.corners is not None and corner_error(t.corners, sc.corners) < 15
        d = BoardFinder("edges").find(sc.frame)
        alone += d is not None and corner_error(d.corners, sc.corners) < 15
    return [
        "",
        f"### Dim busy room, a person walks in after the lock ({n} scenes, no markers)",
        "",
        "| | Board correct at the end |",
        "|---|---:|",
        f"| Finder alone | {alone}/{n} |",
        f"| Finder + tracker | {tracked}/{n} |",
    ]


def main():
    """Run all evaluations and write the report."""
    out = []
    named = {
        "30 degrees": dict(corners=QUAD_30),
        "55 degrees (steep)": dict(corners=QUAD_55),
        "Pale wall": dict(corners=QUAD_30, wall=200),
        "Person covering a corner": dict(corners=QUAD_30, people=PERSON_CORNER),
        "Two people, two corners": dict(corners=QUAD_30, people=TWO_PEOPLE),
    }
    out += [
        "### Hard scenes (largest corner error)",
        "",
        "| Scene | " + " | ".join(FINDERS) + " |",
        "|---|" + "---:|" * len(FINDERS),
    ]
    for label, kw in named.items():
        sc = render(**kw)
        out.append(f"| {label} | " + " | ".join(fmt(run_finder(n, sc)) for n in FINDERS) + " |")

    rng = np.random.default_rng(42)
    ok = {n: 0 for n in FINDERS}
    N = 40
    for k in range(N):
        cx, cy = rng.uniform(800, 1100), rng.uniform(480, 600)
        ang = rng.uniform(0, 60)
        wq = 520 * np.cos(np.radians(ang))
        hq = rng.uniform(330, 420)
        tilt = rng.uniform(0.0, 0.25) * hq
        quad = [
            [cx - wq, cy - hq + tilt],
            [cx + wq, cy - hq - tilt],
            [cx + wq, cy + hq + tilt],
            [cx - wq, cy + hq - tilt],
        ]
        people = [(rng.uniform(550, 750), 900, 170, 330)] if rng.random() < 0.4 else None
        sc = render(quad, wall=int(rng.choice([60, 90, 140, 200])), people=people, seed=k)
        for n in FINDERS:
            e = run_finder(n, sc)
            ok[n] += e is not None and e < 15
    out += [
        "",
        f"### Random sweep: {N} scenes (0-60 degrees, 4 wall shades, 40% with a person)",
        "",
        "Single frames, no history: the finder alone.",
        "",
        "| Detector | Found within 15 px |",
        "|---|---:|",
    ]
    out += [f"| {n} | {ok[n]}/{N} |" for n in FINDERS]
    out += sweep_with_tracking()

    out += [
        "",
        "### Far camera: board ever smaller in a 1920x1080 frame (no markers)",
        "",
        "| Board width | Share of frame | Normal mode | Far mode |",
        "|---:|---:|---:|---:|",
    ]
    for bw in [700, 500, 380, 300, 240, 190, 150, 120]:
        res = {"n": 0, "f": 0}
        for k in range(5):
            r2 = np.random.default_rng(100 + k)
            cx, cy = r2.uniform(500, 1400), r2.uniform(350, 700)
            hw, hh = bw / 2 * np.cos(np.radians(30)), bw * 0.75 / 2
            t = 0.12 * hh
            quad = [
                [cx - hw, cy - hh + t],
                [cx + hw, cy - hh - t],
                [cx + hw, cy + hh + t],
                [cx - hw, cy + hh - t],
            ]
            sc = render(quad, markers=False, blur=0.8, seed=k)
            for key, far in (("n", False), ("f", True)):
                d = BoardFinder("edges", far=far).find(sc.frame)
                res[key] += d is not None and corner_error(d.corners, sc.corners) < 0.02 * bw + 2
        share = (bw * np.cos(np.radians(30))) * bw * 0.75 / (1920 * 1080) * 100
        out.append(f"| {bw} px | {share:.1f}% | {res['n']}/5 | {res['f']}/5 |")
    out += busy_rooms() + hard_conditions() + dim_room_walk_in()
    text = "\n".join(out)
    print(text)
    (HERE / "stress.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
