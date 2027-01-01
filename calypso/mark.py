"""`calypso mark clip.mp4`: mark the four true board corners on a frame of a recorded clip.

The corners are saved in clips/clips.toml as the reference for bench/runs.py. They can be clicked in
any order. A 4x magnifier follows the mouse.

    left click        add a corner
    right click, u    remove the last corner
    c                 remove all corners
    , and .           one frame back or forward
    p and n           one second back or forward
    Enter, s          save
    q, Esc            quit
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .clips import save_truth
from .geometry import order_corners
from .overlay import magnifier

WINDOW = "Calypso - mark the 4 board corners"


class Marks:
    """Marked points in full-resolution frame pixels."""

    def __init__(self, scale: float = 1.0):
        """Create an empty set of points."""
        self.scale = scale  # Display pixels per source frame pixel
        self.points: list[tuple[float, float]] = []

    def click(self, x_disp: float, y_disp: float) -> None:
        """Add a point from display coordinates, up to four points."""
        if len(self.points) < 4:
            self.points.append((x_disp / self.scale, y_disp / self.scale))

    def undo(self) -> None:
        """Remove the last point."""
        if self.points:
            self.points.pop()

    def corners(self) -> np.ndarray | None:
        """Return the corners in TL, TR, BR, BL order, or None before all four are marked."""
        return order_corners(np.float32(self.points)) if len(self.points) == 4 else None


def _draw(frame, marks: Marks, mouse, idx, fps, msg):
    """Draw the frame, the marked corners, the magnifier and the key list."""
    s = marks.scale
    vis = (
        cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if s != 1
        else frame.copy()
    )
    q = marks.corners()
    pts = q if q is not None else np.float32(marks.points)
    for i, (x, y) in enumerate(pts):
        p = (int(x * s), int(y * s))
        cv2.circle(vis, p, 6, (0, 220, 255), 2, cv2.LINE_AA)
        if q is not None:
            cv2.putText(
                vis,
                ["TL", "TR", "BR", "BL"][i],
                (p[0] + 8, p[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )
    if q is not None:
        cv2.polylines(vis, [(q * s).astype(np.int32)], True, (0, 220, 255), 1, cv2.LINE_AA)
    big = (
        magnifier(frame, mouse[0] / s, mouse[1] / s) if mouse is not None else None
    )  # Magnify the corner region four times
    if big is not None:
        vis[10 : 10 + big.shape[0], vis.shape[1] - 10 - big.shape[1] : vis.shape[1] - 10] = big
    t = idx / fps if fps else 0
    lines = [
        f"frame {idx} ({t:.1f} s)  points {len(marks.points)}/4",
        "click corners | u undo | c clear | , . frame | n p 1 s | Enter save | q quit",
        msg,
    ]
    for i, line in enumerate(lines):
        cv2.putText(
            vis, line, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA
        )
        cv2.putText(
            vis,
            line,
            (12, 28 + 26 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return vis


def run(video: str, toml_path: str, frame: int = 0) -> int:
    """Open a clip and let the user mark its four true corners."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"could not open {video}")
        return 2
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    toml = Path(toml_path)
    try:
        rel = str(Path(video).resolve().relative_to(toml.resolve().parent))
    except ValueError:
        rel = str(Path(video).resolve())
    idx, img = frame, None
    marks, mouse, msg = None, None, ""

    def seek(i):
        """Show frame `i`."""
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        return f if ok else None

    def on_mouse(ev, x, y, flags, _):
        """Add a point with the left button and remove one with the right button."""
        nonlocal mouse
        mouse = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            marks.click(x, y)
        elif ev == cv2.EVENT_RBUTTONDOWN:
            marks.undo()

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        if img is None:
            img = seek(idx)
            if img is None:
                print(f"no frame {idx}")
                return 2
            scale = min(1.0, 1400 / img.shape[1], 900 / img.shape[0])
            pts = marks.points if marks else []
            marks = Marks(scale)
            marks.points = list(pts)
        cv2.imshow(WINDOW, _draw(img, marks, mouse, idx, fps, msg))
        k = cv2.waitKey(20) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord("u"):
            marks.undo()
        elif k == ord("c"):
            marks.points.clear()
        elif k in (ord(","), ord("."), ord("n"), ord("p")):
            step = {ord(","): -1, ord("."): 1, ord("n"): int(fps), ord("p"): -int(fps)}[k]
            idx, img = int(np.clip(idx + step, 0, n - 1)), None
        elif k in (13, 10, ord("s")):
            q = marks.corners()
            if q is None:
                msg = "need 4 points before saving"
                continue
            save_truth(toml, rel, idx, q)
            msg = f"saved frame {idx} corners to {toml}"
            print(msg, np.round(q, 1).tolist())
    cap.release()
    cv2.destroyAllWindows()
    return 0
