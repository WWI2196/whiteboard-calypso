"""Display elements of the camera window and the board window."""

from __future__ import annotations

import cv2
import numpy as np

from .pipeline import FrameResult
from .scanbox import draw_box, guide_box

GREEN, AMBER, RED, CYAN, WHITE = (
    (201, 227, 126),
    (0, 190, 255),
    (60, 60, 230),
    (230, 200, 40),
    (255, 255, 255),
)
# Horizontal hit areas in a camera toolbar 940 px wide and 34 px high.
RECORD_AT, SETTINGS_AT = (742, 834), (838, 945)
STATUS_COLOUR = {
    "tracking": GREEN,
    "locked": GREEN,
    "relocked": GREEN,
    "holding": AMBER,
    "outlier": AMBER,
    "occluded": AMBER,
    "lost": RED,
    "manual": CYAN,
}


def _text(img, s, org, scale=0.7, colour=WHITE, thick=2):
    """Draw text with a dark outline that remains readable on any background."""
    # Build the outline from offset copies. A thicker text stroke also increases character
    # offset, leaving a visible tail behind the foreground text.
    x, y = org
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        cv2.putText(
            img, s, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA
        )
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def magnifier(
    frame: np.ndarray, x: float, y: float, r: int = 30, zoom: int = 4
) -> np.ndarray | None:
    """Return an enlarged square around (x, y) with a red cross at its centre."""
    fx, fy = int(x), int(y)
    crop = cv2.copyMakeBorder(frame, r, r, r, r, cv2.BORDER_CONSTANT)[
        fy : fy + 2 * r, fx : fx + 2 * r
    ]
    if crop.shape[:2] != (2 * r, 2 * r):
        return None
    big = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    cv2.drawMarker(big, (zoom * r, zoom * r), (0, 0, 255), cv2.MARKER_CROSS, 30, 1)
    return big


def draw_camera(
    frame: np.ndarray,
    r: FrameResult,
    extra: dict,
    box: np.ndarray | None = None,
    active: int | None = None,
) -> np.ndarray:
    """Draw the camera view with the board outline, the status and the toolbar.

    `box` contains the corners to draw. The default is `r.corners`, or the guide box before a board
    is found. `active` is the index of the corner that is being dragged.
    """
    vis = frame.copy()
    s = max(1.0, frame.shape[1] / 1280)
    found = r.corners is not None
    if box is None:
        box = r.corners if found else guide_box((frame.shape[1], frame.shape[0]))
    draw_box(vis, box, STATUS_COLOUR.get(r.status, WHITE), found, s, active)
    if found and (active is not None or extra.get("details")):
        for i, (x, y) in enumerate(np.asarray(box).astype(int)):
            _text(
                vis, ["TL", "TR", "BR", "BL"][i], (x + int(14 * s), y - int(14 * s)), 0.6 * s, CYAN
            )
    if not found:
        msg = "Keep all four corners in view"
        font = min(frame.shape[1] / 540, 0.9 * s)
        (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, font, 2)
        _text(vis, msg, ((frame.shape[1] - tw) // 2, frame.shape[0] // 2), font, WHITE)
    _camera_controls(vis, r, extra)
    return vis


def _record_label(extra) -> str:
    """Return the text of the record button, with the elapsed time during a recording."""
    seconds = extra.get("recording")
    return "Record" if seconds is None else f"Stop {seconds // 60}:{seconds % 60:02d}"


def _camera_controls(vis, r, extra):
    """Draw the toolbar, the status messages and the optional details panel."""
    h, w = vis.shape[:2]
    scale = min(w / 940, h / 440)
    if scale < 0.25:
        return
    band = int(34 * scale)
    status = STATUS_COLOUR.get(r.status, WHITE)
    held = r.board_view is not None and r.board_raw is None
    title = (
        "Last clear board"
        if held
        else {
            "manual": "Manual corners",
            "lost": "Finding board",
            "occluded": "Board covered",
            "holding": "Holding",
            "outlier": "Checking position",
        }.get(r.status, "Live")
    )
    if extra.get("paused"):
        title, status = "Paused", AMBER
    style = extra.get("clean", "scan")
    style = "Enhanced colour" if style == "scan" else style.capitalize()
    protection = (
        "Off" if not extra.get("person") else ("Translucent" if extra.get("ghost") else "Hidden")
    )
    detail = extra.get("details")
    lines = []
    if detail:
        lines = [
            (
                f"Detector {extra.get('method')}   Source {r.method}   "
                f"Far mode {'on' if extra.get('far') else 'off'}"
                f"   Camera {r.camera}   Backend {extra.get('backend')}"
            ),
            "   ".join(f"{k} {v:.1f} ms" for k, v in r.timings.items()),
            "Drag a corner to adjust   A Auto   M Detector   F Far mode   "
            "P Person removal   G Presenter",
            "B Camera comparison   [ ] History   E Lecture PDF   R Reset   H Close details",
        ]
        if r.size:
            lines.insert(1, f"Board {r.size[0]} x {r.size[1]}   Shape {r.aspect_source}")
        if r.quality:
            lines.insert(0, r.quality.summary())
        lines.append(
            "Presenter detection   "
            + ("MediaPipe and motion" if extra.get("model") else "Motion")
            + "     S Save camera and board     V "
            + _record_label(extra)
        )
        if extra.get("meter") is not None:
            lines.append(
                "    ".join(t for t in (extra["meter"].summary(), extra["meter"].advice()) if t)
            )
        lines.extend(r.warnings)
    elif r.warnings:
        lines = [r.warnings[0]]
    lines = [t for t in lines if t and t != "showing last clear board"]
    height = min(h, band + int(len(lines) * 24 * scale))
    for region in [vis[:height], vis[-band:]] if detail else [vis[:height]]:
        cv2.addWeighted(region, 0.15, np.full_like(region, (44, 40, 39)), 0.9, 0, dst=region)

    def write(text, x, y, colour=WHITE, size=0.5):
        """Draw text at a size that fits the width of the window."""
        thickness = max(1, round(scale))
        length = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thickness)[0][0]
        font = size * min(scale, (w - (x + 8) * scale) / max(1, length))
        cv2.putText(
            vis,
            text,
            (int(x * scale), int(y * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font,
            colour,
            thickness,
            cv2.LINE_AA,
        )

    cv2.circle(vis, (int(17 * scale), int(17 * scale)), int(5 * scale), status, -1, cv2.LINE_AA)
    write(title, 31, 23, status, 0.56)
    write(style, 215, 23)
    write("Presenter   " + protection, 410, 23)
    if detail:
        if r.pose:
            write(f"{r.pose.angle_deg:.0f} deg", 719, 23)
        write(f"{extra.get('fps', 0):.0f} fps", 839, 23)
    else:
        if extra.get("live"):
            write("D Read   H Controls", 598, 23)
            on = extra.get("recording") is not None
            cv2.circle(
                vis,
                (int(753 * scale), int(18 * scale)),
                int(5 * scale),
                RED,
                -1 if on else max(1, round(scale)),
                cv2.LINE_AA,
            )
            write(_record_label(extra), 763, 23, (120, 120, 255) if on else WHITE)
            write("L  Settings", 848, 23, CYAN)
        else:
            write("D  Read     K  Save     H  Controls", 646, 23)
    for i, line in enumerate(lines):
        write(line, 14, 52 + i * 24, WHITE if detail else AMBER, 0.46)
    meter = extra.get("meter")
    if not detail:
        if meter is not None and meter.level:
            colour = {"Good": GREEN, "Busy": AMBER}.get(meter.level, RED)
            strip = vis[-int(26 * scale) :]
            cv2.addWeighted(strip, 0.15, np.full_like(strip, (44, 40, 39)), 0.9, 0, dst=strip)
            cv2.circle(
                vis, (int(17 * scale), h - int(13 * scale)), int(4 * scale), colour, -1, cv2.LINE_AA
            )
            advice = meter.advice()
            write(
                meter.summary() + (f"    {advice}" if advice else ""),
                31,
                h / scale - 8,
                WHITE if meter.level == "Good" and not advice else AMBER,
                0.43,
            )
        return
    hint = "Space  Resume" if extra.get("paused") else "Space  Pause"
    write(
        f"{hint}      C  Style      B  Compare      D  Read      "
        "K  Save board      H  Close      Q  Quit",
        15,
        h / scale - 11,
    )


def reading_lines(board):
    """Find groups of ink in reading order and score them for automatic selection."""
    h, w = board.shape[:2]
    scale = min(1.0, 640 / max(w, h))
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(board, (w, h), interpolation=cv2.INTER_AREA)
    light = np.median(small[::8, ::8]) >= 105
    ink = small.min(axis=2) < 158 if light else small.max(axis=2) > 140
    rim = max(1, round(0.028 * min(w, h)))
    ink[:rim] = ink[-rim:] = False
    ink[:, :rim] = ink[:, -rim:] = False
    reach = max(3, round(0.017 * w))
    grouped = cv2.dilate(np.uint8(ink), np.ones((3, 2 * reach + 1), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)
    lines = []
    for index, (x, y, width, height, _) in enumerate(stats[1:], 1):
        patch = np.s_[y : y + height, x : x + width]
        points = ink[patch] & (labels[patch] == index)
        area = np.count_nonzero(points)
        if area < 18:
            continue
        dx, dy, width, height = cv2.boundingRect(np.uint8(points))
        if width < max(8, 0.017 * w) or height < 2 or height > 0.2 * h:
            continue
        score = min(1.0, area / 110) * min(width, 0.4 * w) / max(5, height)
        centre = ((x + dx + width / 2) / w, (y + dy + height / 2) / h)
        lines.append((centre, score))
    return sorted(lines, key=lambda item: item[0][::-1])


def step_line(board, centre=None, delta=0):
    """Return the position of the next or previous line of writing."""
    lines = reading_lines(board)
    if not lines:
        return centre or (0.5, 0.5)
    if centre is None or delta == 0:
        return max(lines, key=lambda item: item[1])[0]
    nearest = min(
        range(len(lines)),
        key=lambda i: np.hypot(lines[i][0][0] - centre[0], lines[i][0][1] - centre[1]),
    )
    return lines[(nearest + delta) % len(lines)][0]


def reading_strip(board, centre=None, zoom=1.0):
    """Return an enlarged view of the selected line for the local board window."""
    overview = fit(board, 1100, 600).copy()
    H, W = overview.shape[:2]
    h, w = board.shape[:2]
    if centre is None:
        centre = step_line(board)
    dx, dy = max(1, round(w * 0.4 / zoom)), max(1, round(h * 0.1 / zoom))
    x = min(max(0, round(w * centre[0] - dx / 2)), w - dx)
    y = min(max(0, round(h * centre[1] - dy / 2)), h - dy)
    a, b = round(x * W / w), round(y * H / h)
    c, d = round((x + dx) * W / w), round((y + dy) * H / h)
    cv2.rectangle(overview, (a, b), (c, d), (212, 86, 32), 2, cv2.LINE_AA)
    scale = min(W / dx, 142 / dy)
    sw, sh = max(1, round(dx * scale)), max(1, round(dy * scale))
    strip = np.full((sh + 5, W, 3), (246, 244, 243), np.uint8)
    left = (W - sw) // 2
    strip[5:, left : left + sw] = cv2.resize(
        board[y : y + dy, x : x + dx], (sw, sh), interpolation=cv2.INTER_CUBIC
    )
    return np.vstack((overview, strip)), centre, (W, H)


def board_caption(image, text):
    """Add a caption below the board, outside the pixels that are shared and exported."""
    bar = np.full((34, image.shape[1], 3), (246, 244, 243), np.uint8)
    cv2.circle(bar, (15, 17), 4, (212, 86, 32), -1, cv2.LINE_AA)
    cv2.putText(
        bar,
        text,
        (29, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.1, min(0.49, (image.shape[1] - 38) / (20 * max(len(text), 1)))),
        (49, 43, 41),
        1,
        cv2.LINE_AA,
    )
    return np.vstack((image, bar))


def frame_board(board: np.ndarray) -> np.ndarray:
    """Add a thin border and a margin around the board."""
    h, w = board.shape[:2]
    rim = max(5, round(min(w, h) * 0.01))
    out = cv2.copyMakeBorder(board, rim, rim, rim, rim, cv2.BORDER_CONSTANT, value=(246, 244, 243))
    cv2.rectangle(out, (rim - 1, rim - 1), (w + rim, h + rim), (222, 218, 217))
    return out


def waiting_board(size=(1200, 900), msg: str = "Looking for the board...") -> np.ndarray:
    """Return the picture that is shown until a board is found."""
    img = np.full((size[1], size[0], 3), 255, np.uint8)
    font, y = cv2.FONT_HERSHEY_SIMPLEX, size[1] // 2
    hint = "Keep all four corners in view. Tracking starts automatically."
    cv2.putText(img, msg, (40, y), font, 1.2, (40, 37, 32), 2, cv2.LINE_AA)
    cv2.putText(img, hint, (40, y + 50), font, 0.7, (108, 99, 96), 1, cv2.LINE_AA)
    return img


def fit(img: np.ndarray, max_w: int = 960, max_h: int = 720) -> np.ndarray:
    """Reduce an image that is larger than the window."""
    s = min(1.0, max_w / img.shape[1], max_h / img.shape[0])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
