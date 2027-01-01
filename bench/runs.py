"""Evaluation of every recorded test clip in one table.

    uv run python bench/runs.py                      # clips/clips.toml -> bench/runs.md
    uv run python bench/runs.py --clips other.toml --out logs/
    uv run python bench/runs.py --demo               # create and evaluate 3 rendered clips

Every clip is processed with its own clock. The output contains logs/<clip>.csv, the board at the
middle and the end, the worst frame with the true corners (green) and the detected corners (red),
and one Markdown table.

The corner error is the largest distance to the marked corners. A result is correct below 15 px at
1080p, scaled with the height of the clip, as in bench/stress.py.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from calypso.clips import load, truth_at  # noqa: E402
from calypso.native import BACKEND  # noqa: E402
from calypso.pipeline import Pipeline  # noqa: E402
from calypso.settings import load as load_settings  # noqa: E402

STAGES = ("monitor", "detect", "warp", "clean", "occlusion")
CONDITIONS = ("angle", "distance_m", "lighting", "person", "markers")


def settings_for(clip: dict, base: Path | None = None):
    """Return the settings for one clip."""
    s = load_settings(clip.get("preset", "classroom"))
    if clip.get("board"):
        s.board.size_cm = clip["board"]
        s.board.marker_cm = clip.get("marker_cm", s.board.marker_cm)
        s.board.margin_cm = clip.get("margin_cm", s.board.margin_cm)
    if clip.get("method"):
        s.detect.method = clip["method"]
    s.occlusion.segmenter = clip.get(
        "segmenter", s.occlusion.segmenter
    )  # Live capture enables deblurring automatically
    if clip.get("calibration"):
        s.camera.calibration = str(base / clip["calibration"]) if base else clip["calibration"]
    return s.validate()


def run_clip(clip: dict, base: Path, out: Path) -> dict:
    """Process one clip and return its results."""
    path = base / clip["file"]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"file": clip["file"], "error": "cannot open"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    pipe = Pipeline(settings_for(clip, base))
    stem = Path(clip["file"]).stem
    errs, found, stage_ms, total_ms, warn, angles = [], 0, {k: [] for k in STAGES}, [], {}, []
    worst = (-1.0, None, None, None, -1)
    log_fh = open(out / f"{stem}.csv", "w", newline="")
    log = csv.writer(log_fh)
    log.writerow(
        [
            "frame",
            "t",
            "status",
            "method",
            "markers",
            "camera",
            "x0",
            "y0",
            "x1",
            "y1",
            "x2",
            "y2",
            "x3",
            "y3",
            "error_px",
            *[f"{k}_ms" for k in STAGES],
            "total_ms",
            "warnings",
        ]
    )
    i, frame_h = 0, 1080
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_h = frame.shape[0]
        r = pipe.process(frame, now=i / fps)
        truth = truth_at(clip, i)
        if truth is not None and pipe.undistort is not None:
            truth = pipe.undistort.points(truth)  # Ground truth is marked in raw frame coordinates
        err = None
        if r.pose is not None:
            angles.append(r.pose.angle_deg)
        if r.corners is not None:
            found += 1
            if truth is not None:
                err = float(np.max(np.linalg.norm(r.corners - truth, axis=1)))
        elif truth is not None:
            err = float("inf")
        if err is not None:
            errs.append(err)
            if err > worst[0]:
                worst = (err, frame.copy(), truth, r.corners, i)
        for k in STAGES:
            stage_ms[k].append(r.timings.get(k, 0.0))
        total_ms.append(r.timings.get("total", 0.0))
        for w in r.warnings:
            key = w.split(":")[0].split("(")[0].strip()
            warn[key] = warn.get(key, 0) + 1
        c = r.corners.ravel().tolist() if r.corners is not None else [""] * 8
        log.writerow(
            [
                i,
                f"{i / fps:.3f}",
                r.status,
                r.method,
                r.detection.markers if r.detection else 0,
                r.camera,
                *[f"{v:.1f}" if v != "" else "" for v in c],
                "" if err is None else f"{err:.2f}",
                *[f"{stage_ms[k][-1]:.2f}" for k in STAGES],
                f"{total_ms[-1]:.2f}",
                "; ".join(r.warnings),
            ]
        )
        if r.board_view is not None and i in (n_total // 2, n_total - 1):
            cv2.imwrite(
                str(out / f"{stem}_board_{'mid' if i == n_total // 2 else 'end'}.jpg"), r.board_view
            )
        i += 1
    wall = time.perf_counter() - t0
    log_fh.close()
    cap.release()
    if worst[1] is not None:
        img = worst[1]
        if worst[2] is not None:
            cv2.polylines(img, [worst[2].astype(np.int32)], True, (0, 220, 0), 2, cv2.LINE_AA)
        if worst[3] is not None:
            cv2.polylines(img, [worst[3].astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(
            img,
            f"frame {worst[4]}  error {worst[0]:.1f} px  green=true red=found",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(out / f"{stem}_worst.jpg"), img)
    tol = 15.0 * frame_h / 1080
    e = np.array(errs) if errs else np.array([np.nan])
    finite = e[np.isfinite(e)]
    return {
        "file": clip["file"],
        "frames": i,
        "found": found / max(i, 1),
        "correct": float(np.mean(e < tol)) if errs else float("nan"),
        "median": float(np.median(finite)) if finite.size else float("nan"),
        "p95": float(np.percentile(finite, 95)) if finite.size else float("nan"),
        "worst": float(e.max()) if errs else float("nan"),
        "worst_frame": worst[4],
        "ms": float(np.mean(total_ms)) if total_ms else 0.0,
        "angle": float(np.median(angles)) if angles else float("nan"),
        "fps": i / wall if wall > 0 else 0.0,
        "stages": {k: float(np.mean(v)) if v else 0.0 for k, v in stage_ms.items()},
        "warnings": warn,
        "clip": clip,
    }


def _pct(x):
    """Format a share as a percentage."""
    return "-" if x != x else f"{100 * x:.0f}%"


def _px(x):
    """Format a distance in pixels."""
    return "-" if x != x else ("lost" if x == float("inf") else f"{x:.1f}")


def table(results: list[dict]) -> str:
    """Format all results as a Markdown table."""
    out = [
        f"Backend: {BACKEND}. Error = largest corner error vs hand-marked corners (px). "
        "Correct = frames under 15 px at 1080p (scaled).",
        "",
        "| # | Clip | "
        + " | ".join(c.replace("_m", " (m)") for c in CONDITIONS)
        + " | Measured angle | Found | Correct | Median err | 95% err | Worst (frame) | ms/frame "
        "| FPS | Words read | Result | Notes |",
        "|---|---|"
        + "---|" * len(CONDITIONS)
        + "---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for k, r in enumerate(results, 1):
        c = r.get("clip", {})
        cond = " | ".join(str(c.get(x, "")) for x in CONDITIONS)
        if "error" in r:
            out.append(
                f"| {k} | {r['file']} | {cond} | " + " | ".join(["-"] * 10) + f" | {r['error']} |"
            )
            continue
        note = c.get("notes", "")
        if c.get("expect_fail"):
            note = ("expected to fail. " + note).strip()
        if r["warnings"]:
            note += " Warnings: " + ", ".join(f"{k} x{v}" for k, v in sorted(r["warnings"].items()))
        ang = "-" if r["angle"] != r["angle"] else f"{r['angle']:.0f} deg"
        out.append(
            f"| {k} | {r['file']} | {cond} | {ang} | {_pct(r['found'])} | {_pct(r['correct'])} | "
            f"{_px(r['median'])} | {_px(r['p95'])} | {_px(r['worst'])} ({r['worst_frame']}) | "
            f"{r['ms']:.1f} | {r['fps']:.0f} | {c.get('words', '')} | {c.get('result', '')} | "
            f"{note.strip()} |"
        )
    out += [
        "",
        "Mean time per stage (ms):",
        "",
        "| Clip | " + " | ".join(STAGES) + " |",
        "|---|" + "---:|" * len(STAGES),
    ]
    for r in results:
        if "stages" in r:
            out.append(
                f"| {r['file']} | " + " | ".join(f"{r['stages'][k]:.1f}" for k in STAGES) + " |"
            )
    return "\n".join(out)


def make_demo(folder: Path) -> Path:
    """Create three rendered clips with known corners."""
    from calypso.clips import dump
    from scenes import QUAD_30, QUAD_55, render

    folder.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "demo_30deg_markers.mp4",
            QUAD_30,
            True,
            None,
            dict(angle=30, markers=True, person="none"),
        ),
        (
            "demo_55deg_person.mp4",
            QUAD_55,
            True,
            "walk",
            dict(angle=55, markers=True, person="walking"),
        ),
        (
            "demo_30deg_edges_person.mp4",
            QUAD_30,
            False,
            "walk",
            dict(angle=30, markers=False, person="walking"),
        ),
    ]
    clips = []
    for name, quad, markers, person, cond in specs:
        q = np.float32(quad) * 2 / 3
        vw = cv2.VideoWriter(str(folder / name), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
        truth = None
        for k in range(60):
            people = [(250 + 10 * k, 620, 110, 220)] if person and 20 <= k < 50 else None
            sc = render(q.tolist(), markers=markers, people=people, seed=k, size=(1280, 720))
            truth = sc.corners
            vw.write(sc.frame)
        vw.release()
        clip = {
            "file": name,
            **cond,
            "distance_m": 3,
            "lighting": "on",
            "notes": "synthetic demo clip",
            "truth_frames": [0],
            "truth": [truth.round(1).tolist()],
        }
        if markers:
            clip.update(board="120x90", marker_cm=10, margin_cm=2)
        else:
            clip["method"] = "edges"
        clips.append(clip)
    toml = folder / "clips.toml"
    toml.write_text(dump(clips))
    return toml


def main(argv=None) -> list[dict]:
    """Evaluate the clips and write the table."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--clips", default=str(ROOT / "clips" / "clips.toml"))
    ap.add_argument("--out", default=str(ROOT / "logs"))
    ap.add_argument("--table", default=str(ROOT / "bench" / "runs.md"))
    ap.add_argument(
        "--demo", action="store_true", help="make synthetic demo clips in logs/demo first"
    )
    a = ap.parse_args(argv)
    clips_path = Path(a.clips)
    if a.demo:
        clips_path = make_demo(Path(a.out) / "demo")
    clips = load(clips_path)
    if not clips:
        print(
            f"no clips in {clips_path}: record some, list them there (see calypso/clips.py), "
            "mark corners with `calypso mark <clip>`; or try --demo"
        )
        return []
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for c in clips:
        print(f"running {c['file']} ...", flush=True)
        results.append(run_clip(c, clips_path.parent, out))
    text = table(results)
    print(text)
    Path(a.table).write_text(f"# Test runs ({clips_path.name})\n\n{text}\n")
    return results


if __name__ == "__main__":
    main()
