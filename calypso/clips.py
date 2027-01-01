"""Test clips: their conditions and hand-marked true corners.

`clips/clips.toml` lists every recorded clip:

    [[clip]]
    file = "angle30_near.mp4"       # relative to the TOML file
    angle = 30                      # degrees off-axis (free-form conditions below)
    distance_m = 2
    lighting = "on"
    person = "walking"
    markers = true
    notes = ""
    preset = "classroom"            # Calypso settings for this run (optional)
    board = "180x120"               # measured board (optional)
    calibration = "../camera.json"  # from `calypso calibrate`, relative to this file (optional)
    marker_cm = 6
    margin_cm = 2
    expect_fail = false
    segmenter = true                # person model, as in a live run (optional)
    words = "9/10"                  # read by somebody who does not know the text (optional)
    result = "pass"                 # pass or fail, judged by a person (optional)
    truth_frames = [0]              # frames where the corners were marked
    truth = [[[812.0, 220.5], [1490.0, 300.0], [1478.5, 860.0], [830.0, 940.0]]]

A clip can be marked on several frames (before and after a camera bump); each frame
uses the latest marking at or before it. `calypso mark` fills `truth_frames` and `truth`.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np

CORNER_KEYS = ("truth_frames", "truth")


def load(path: str | Path) -> list[dict]:
    """Read the list of test clips and check that each entry is complete."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, "rb") as fh:
        clips = tomllib.load(fh).get("clip", [])
    for c in clips:
        if "file" not in c:
            raise ValueError(f"{path}: every [[clip]] needs a file")
        if len(c.get("truth_frames", [])) != len(c.get("truth", [])):
            raise ValueError(f"{path}: {c['file']}: truth_frames and truth differ in length")
        for q in c.get("truth", []):
            if np.asarray(q).shape != (4, 2):
                raise ValueError(f"{path}: {c['file']}: each truth entry needs 4 [x, y] corners")
    return clips


def truth_at(clip: dict, frame: int) -> np.ndarray | None:
    """True corners for a frame: the latest marking at or before it (None before any)."""
    best = None
    for f, q in sorted(
        zip(clip.get("truth_frames", []), clip.get("truth", [])), key=lambda t: t[0]
    ):
        if f <= frame:
            best = np.float32(q)
    return best


def _value(v) -> str:
    """Write one value the way TOML wants it."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(round(float(v), 2))
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, (list, tuple, np.ndarray)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    raise TypeError(f"cannot write {type(v).__name__} to TOML")


def dump(clips: list[dict]) -> str:
    """TOML text for a list of clip tables (flat values and nested lists only)."""
    out = ["# Calypso test clips: conditions and true corners. See calypso/clips.py.", ""]
    for c in clips:
        out.append("[[clip]]")
        for k, v in c.items():
            out.append(f"{k} = {_value(v)}")
        out.append("")
    return "\n".join(out)


def save_truth(path: str | Path, file: str, frame: int, corners) -> dict:
    """Save corners for `file` at `frame`, adding the clip if new. Returns the entry."""
    path = Path(path)
    clips = load(path)
    clip = next((c for c in clips if c["file"] == file), None)
    if clip is None:
        clip = {"file": file, "notes": ""}
        clips.append(clip)
    pairs = dict(zip(clip.get("truth_frames", []), clip.get("truth", [])))
    pairs[int(frame)] = np.round(np.asarray(corners, np.float64), 1).tolist()
    clip["truth_frames"] = sorted(pairs)
    clip["truth"] = [pairs[f] for f in clip["truth_frames"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump(clips))
    return clip
