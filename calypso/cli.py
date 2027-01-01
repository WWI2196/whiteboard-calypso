"""Command line interface of Calypso.

    calypso                         live view from camera 0
    calypso run --source 1          another camera, a video file, an image or a stream address
    calypso run --board 120x90 --marker 6 --margin 2
                                    measured board with corner markers: exact proportions, and
                                    two visible markers are enough
    calypso run --preset far        camera at the back of the room
    calypso run --serve             web viewer for other devices and the headset
                                    (add --cert and --key for VR over Wi-Fi)
    calypso run --source clip.mp4 --headless --log run.csv
                                    process a clip without windows and log every frame
    calypso export --source clip.mp4 --pdf lecture.pdf
                                    lecture PDF with one page per saved board state
    calypso record --out clips/01.mp4 --seconds 40
                                    record a test clip with a preview
    calypso mark clip.mp4           mark the four true corners of a test clip for bench/runs.py
    calypso markers                 printable A4 sheet with the four corner markers
    calypso calibrate               measure the lens with the printed ChArUco sheet
    calypso calibration-demo        practise the calibration without a camera
    calypso models                  download the optional person segmentation model
    calypso info                    show the versions and the active backend

Keys in the camera window:

    q, Esc   quit                            space    pause
    r        find the board again            a        automatic corners after a manual change
    m        detector: auto, aruco, edges    f        far mode
    c        cleaning style                  p        person removal
    g        translucent person              b        compare with the camera picture
    d        reading strip                   , .      previous or next line in the strip
    - +      zoom of the reading strip       h        details panel
    l        lens calibration                v        start or stop a video recording
    k        save the clean board            s        save the camera picture and the board
    [ ]      earlier or later saved board    e        export the saved boards as a PDF
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import traceback
from pathlib import Path

import cv2

from . import __version__
from .native import BACKEND, BACKEND_INFO
from .overlay import fit, frame_board

CLEAN_ORDER = [
    "natural",
    "scan",
    "colour",
    "faint",
    "dark",
    "mono",
    "divide",
    "blackhat",
    "adaptive",
    "raw",
]
METHOD_ORDER = ["auto", "aruco", "edges"]


def _settings_from_args(a):
    """Combine the preset, the settings file and the command line arguments."""
    from .settings import load

    s = load(a.preset, a.config)
    if a.source is not None:
        s.camera.source = a.source
    if a.width is not None:
        s.camera.width = a.width
    if a.height is not None:
        s.camera.height = a.height
    if a.board:
        s.board.size_cm = a.board
    if a.marker is not None:
        s.board.marker_cm = a.marker
    if a.margin is not None:
        s.board.margin_cm = a.margin
    if a.method:
        s.detect.method = a.method
    if a.far:
        s.detect.far = True
    if a.clean:
        s.clean.preset = a.clean
    if a.no_person:
        s.occlusion.enabled = False
    if a.no_ghost:
        s.occlusion.ghost = False
    if a.segmenter is not None:
        s.occlusion.segmenter = a.segmenter
    if a.size:
        s.output.long_side = a.size
    if a.serve:
        s.serve.enabled = True
    if a.port is not None:
        s.serve.port = a.port
    if a.host:
        s.serve.host = a.host
    if a.cert:
        s.serve.certfile, s.serve.keyfile = a.cert, a.key
    if a.calibration:
        s.camera.calibration = a.calibration
    if getattr(a, "no_auto_calibrate", False):
        s.camera.auto_calibrate = False
    return s.validate()


def start_server(s, history=None):
    """Start the web viewer, print its address and return the server."""
    from .serve import BoardServer

    v = s.serve
    srv = BoardServer(v.host, v.port, v.quality, v.certfile, v.keyfile, history=history).start()
    if v.host in ("127.0.0.1", "localhost"):
        print(f"Local viewer: {srv.url}")
        if srv.scheme == "http" and s.preset == "vr":
            print(f"Quest USB (if authorised): adb reverse tcp:{srv.port} tcp:{srv.port}")
            print(f"Then open http://localhost:{srv.port}/ in the headset browser.")
    else:
        print(f"Viewer: {srv.url}  (open on the same local network)")
        if srv.scheme == "http":
            print("For immersive VR use HTTPS or a local USB connection. See README.")
        print(f"Choose the camera: {srv.scheme}://localhost:{srv.port}/  (only on this computer)")
    return srv


def cmd_run(a) -> int:
    """Run Calypso on a camera or a clip.

    Each iteration reads the latest frame, runs the pipeline, updates the windows and publishes the
    board to the web viewer.
    """
    from .capture import open_source
    from .overlay import (
        RECORD_AT,
        SETTINGS_AT,
        board_caption,
        draw_camera,
        fit,
        magnifier,
        reading_strip,
        step_line,
        waiting_board,
    )
    from .perf import DeviceMeter
    from .pipeline import Pipeline
    from .recorder import Recorder, videos_folder
    from .scanbox import CornerEditor, ScanBox

    try:
        s = _settings_from_args(a)
    except ValueError as exc:
        print(f"settings error: {exc}", file=sys.stderr)
        return 2
    src = open_source(
        s.camera.source, s.camera.width, s.camera.height, realtime=not a.headless, loop=a.loop
    )
    if src.is_live:
        # Reduce the thread switch interval to avoid starving camera capture.
        # On a busy Windows PC the default interval reduced capture from 30 to 16 fps.
        sys.setswitchinterval(0.0002)
    from .person import available

    auto = a.segmenter is None and not a.config and src.is_live and s.occlusion.enabled
    if auto:
        s.occlusion.segmenter = available()
    try:
        pipe = Pipeline(s)
    except (RuntimeError, OSError, ImportError, ValueError) as exc:
        if not auto or not s.occlusion.segmenter:
            src.release()
            print(f"Cannot start the board processor. {exc}", file=sys.stderr)
            return 2
        print(f"Using motion detection only. {exc}", file=sys.stderr)
        s.occlusion.segmenter = False
        pipe = Pipeline(s)
    saved_until = 0.0
    notice = ""
    meter = DeviceMeter()
    try:
        srv = start_server(s, pipe.history) if s.serve.enabled else None
    except OSError as exc:
        src.release()
        pipe.close()
        print(
            f"Cannot start the viewer on port {s.serve.port}: {exc.strerror}. "
            "Stop the other Calypso, or choose another port with --port.",
            file=sys.stderr,
        )
        return 2
    rewind = None  # History index while rewound, or None for live view
    source_label = "network stream" if "://" in s.camera.source else s.camera.source
    print(f"Calypso {__version__} | {BACKEND_INFO} | source {source_label} | preset {s.preset}")
    out_dir = Path(s.output.snapshots)
    log = None
    if a.log:
        fh = open(a.log, "w", newline="")
        log = csv.writer(fh)
        log.writerow(
            [
                "frame",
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
                "angle_deg",
                "distance_cm",
                "detect_ms",
                "clean_ms",
                "total_ms",
                "warnings",
            ]
        )
    paused, frame, last_id, fps, t_last, n = False, None, None, 0.0, time.perf_counter(), 0
    r = recorder = None
    failed = 0  # Consecutive camera frames that failed processing
    t_mirror = 0.0
    details = compare = reading = False
    line = {"centre": None, "size": (1, 1)}
    line_zoom = 1.0
    last_size = None
    box, editor = ScanBox(), CornerEditor()
    ui = {
        "scale": 1.0,
        "mouse": None,
        "redo": False,
        "quad": None,
    }  # Displayed quad in camera coordinates
    aspect = pipe.model.width / pipe.model.height if pipe.model else 4 / 3
    t_draw = time.perf_counter()

    def stop_recording() -> str:
        """Finish the video and return a message with its location."""
        path = recorder.stop()
        print(
            f"saved {path}" if path else f"Recording failed. {recorder.error or 'No picture came.'}"
        )
        return f"Video saved in the {path.parent.name} folder" if path else "Recording failed"

    def on_mouse(ev, x, y, flags, _):
        """Handle the toolbar buttons and corner adjustment in the camera window."""
        # Convert mouse coordinates to frame coordinates. Allow dragging corners of both
        # an active outline and the initial guide.
        if ui.get("setup"):
            if ev == cv2.EVENT_LBUTTONDOWN:
                ui["action"] = ui["setup"].click(x, y)
            return
        if src.is_live and not details and frame is not None:
            scale = min(frame.shape[1] / 940, frame.shape[0] / 440) * ui["scale"]
            if ev == cv2.EVENT_LBUTTONDOWN and y <= 34 * scale:
                for name, (left, right) in (("open", SETTINGS_AT), ("record", RECORD_AT)):
                    if left * scale <= x <= right * scale:
                        ui[name] = True
                        return
        p = (x / ui["scale"], y / ui["scale"])
        ui["mouse"] = p
        if ev == cv2.EVENT_LBUTTONDOWN:
            editor.press(p, ui["quad"], 25 / ui["scale"])
        elif ev == cv2.EVENT_MOUSEMOVE and editor.active is not None:
            pipe.set_corners(editor.drag(p))
            ui["redo"] = True
        elif ev == cv2.EVENT_LBUTTONUP:
            editor.release()

    def on_board(ev, x, y, flags, _):
        """Select the line to enlarge in the board window."""
        width, height = line["size"]
        if reading and (
            ev == cv2.EVENT_LBUTTONDOWN
            or ev == cv2.EVENT_MOUSEMOVE
            and flags & cv2.EVENT_FLAG_LBUTTON
        ):
            if 0 <= x < width and 0 <= y < height:
                line["centre"] = (x / width, y / height)

    if not a.headless:
        cv2.namedWindow("Calypso - board")
        cv2.setMouseCallback("Calypso - board", on_board)
        cv2.namedWindow("Calypso - camera")
        cv2.setMouseCallback("Calypso - camera", on_mouse)
    connection = None
    if srv is not None and src.is_live:
        srv.camera = getattr(src, "spec", None)
    pending_key = 255
    drawn_view = drawn_caption = None
    try:
        while True:
            if srv is not None and srv.wanted_camera is not None:
                try:
                    new = open_source(str(srv.wanted_camera), s.camera.width, s.camera.height)
                    src.release()
                    src, last_id = (
                        new,
                        None,
                    )  # Changing the input identity resets the pipeline below
                    print(f"Camera {src.spec} chosen in the viewer")
                except (
                    SystemExit
                ) as exc:  # Keep the previous camera if the replacement delivers no frame
                    print(exc, file=sys.stderr)
                srv.camera_chosen(src.spec)
            if not paused or frame is None:
                if src.is_live and hasattr(src, "snapshot"):
                    f, fid, current_connection = src.snapshot()
                else:
                    f, fid = src.read()
                    current_connection = None
                if f is None:
                    if src.is_live:
                        time.sleep(0.005)
                        continue
                    break  # Reached the end of a video file
                if fid == last_id and src.is_live:
                    time.sleep(0.002)
                    if not a.headless:
                        if pending_key == 255:
                            pending_key = cv2.pollKey() & 255
                        if pending_key in (27, ord("q")):
                            break
                    continue
                frame, last_id = f, fid
                t_read = time.time()
                if src.is_live and (
                    frame.shape[:2] != last_size or current_connection != connection
                ):
                    from .guided import restore_profile

                    notice = restore_profile(
                        pipe,
                        current_connection[1] if current_connection else None,
                        frame.shape[1::-1],
                        initial=last_size is None,
                    )
                    connection = ui["connection"] = current_connection
                    if notice:
                        print(notice)
                        saved_until = time.perf_counter() + 5
                    last_size = frame.shape[:2]
                    print(f"Camera delivered {last_size[1]}x{last_size[0]} pixels")
                    box, editor = ScanBox(), CornerEditor()
                # Headless clips run faster than real time, so use the clip's clock.
                clip_t = (n + 1) / src.fps if a.headless and not src.is_live and src.fps else None
                try:
                    r = pipe.process(frame, now=clip_t)
                    failed = 0
                except Exception:
                    if not src.is_live:
                        raise
                    # Keep serving the last valid board if a live frame fails processing.
                    failed += 1
                    if failed % 30 == 1:
                        traceback.print_exc()
                        print("Skipped a camera picture after this error.", file=sys.stderr)
                    if failed % 30 == 0:
                        pipe.reset()
                    continue
                if clip_t is None:
                    meter.update(fid, r.timings)
                if srv is not None and r.board_view is not None:
                    status = "holding" if r.camera == "black" else r.status
                    srv.publish(
                        r.board_view,
                        t_read,
                        camera=frame if r.frame is None else r.frame,
                        corners=r.corners,
                        status=status,
                        device=meter.summary(),
                        quality=r.quality.public() if r.quality else None,
                        proc_ms=r.timings.get("total", 0.0),
                        angle=r.pose.angle_deg if r.pose else None,
                    )
                n += 1
                now = time.perf_counter()
                fps = (
                    0.9 * fps + 0.1 / max(now - t_last, 1e-6)
                    if fps
                    else 1.0 / max(now - t_last, 1e-6)
                )
                t_last = now
                if log:
                    c = r.corners.ravel().tolist() if r.corners is not None else [""] * 8
                    pz = r.pose
                    log.writerow(
                        [
                            n,
                            r.status,
                            r.method,
                            r.detection.markers if r.detection else 0,
                            r.camera,
                            *c,
                            f"{pz.angle_deg:.1f}" if pz else "",
                            f"{pz.distance_cm:.0f}" if pz and pz.distance_cm else "",
                            f"{r.timings.get('detect', 0):.2f}",
                            f"{r.timings.get('clean', 0):.2f}",
                            f"{r.timings.get('total', 0):.2f}",
                            "; ".join(r.warnings),
                        ]
                    )
                if a.headless:
                    if a.max_frames and n >= a.max_frames:
                        break
                    continue
            if a.headless:
                continue
            if (
                paused and ui["redo"] and frame is not None
            ):  # Reprocess the paused frame after a manual corner edit
                r = pipe.process(frame)
                if r.notice:
                    notice, saved_until = r.notice, time.perf_counter() + 5
                    print(notice)
            ui["redo"] = False
            extra = {
                "live": src.is_live,
                "paused": paused,
                "details": details,
                "backend": BACKEND,
                "method": pipe.finder.method,
                "far": pipe.finder.far,
                "clean": pipe.cleaner.preset,
                "person": s.occlusion.enabled,
                "ghost": s.occlusion.ghost,
                "fps": fps,
                "meter": meter,
                "model": pipe.segmenter is not None,
                "recording": recorder.seconds if recorder else None,
            }
            shown = r.frame if r.frame is not None else frame
            if recorder is not None and not paused:
                recorder.add(shown, r.corners, r.board_view)
            t_now = time.perf_counter()
            quad = box.update(
                r.corners,
                (shown.shape[1], shown.shape[0]),
                t_now - t_draw,
                aspect,
                snap=editor.active is not None or r.status in ("manual", "relocked"),
            )
            t_draw, ui["quad"] = t_now, quad
            cam = draw_camera(shown, r, extra, box=quad, active=editor.active)
            ui["scale"] = min(
                1.0, 960 / cam.shape[1], 720 / cam.shape[0]
            )  # Match the scale used when fitting the camera preview
            cam = fit(cam)
            big = (
                magnifier(shown, *ui["mouse"])
                if editor.active is not None and ui["mouse"]
                else None
            )
            if big is not None:
                cam[-10 - big.shape[0] : -10, -10 - big.shape[1] : -10] = big
            cv2.imshow("Calypso - camera", cam)
            view = r.board_view if r is not None and r.board_view is not None else waiting_board()
            caption = "Live board" if r.board_raw is not None else "Last clear board"
            if r.board_view is None:
                caption = "Finding board"
            if compare and r.board_raw is not None:
                view = r.board_raw
                caption = "Camera crop   /   Local preview only   /   B to return to board"
            hist = pipe.history
            if rewind is not None and hist is not None and hist.items:
                rewind = min(rewind, len(hist.items) - 1)
                view = hist.image(rewind)
                it = hist.items[rewind]
                caption = (
                    f"Saved board {rewind + 1} of {len(hist.items)}   /   "
                    f"{time.strftime('%H:%M:%S', time.localtime(it.t))}   /   ] to advance"
                )
            if paused:
                caption = "Paused" if caption == "Live board" else "Paused   /   " + caption
            if t_now < saved_until:
                caption += "   /   " + notice
            # Refresh the reading strip while active. Otherwise redraw only when
            # the displayed image or caption changes.
            if reading or view is not drawn_view or caption != drawn_caption:
                drawn_view, drawn_caption = view, caption
                framed = frame_board(view)
                if reading and r.board_view is not None:
                    display, line["centre"], line["size"] = reading_strip(
                        framed, line["centre"], line_zoom
                    )
                    caption += "    /    , .  Change line    /    - +  Zoom    /    D  Close"
                    drawn_view = None
                else:
                    display = fit(framed, 1100, 766)
                board_win = board_caption(display, caption)
                cv2.imshow("Calypso - board", board_win)
            if a.mirror and t_now - t_mirror >= 1.0:
                # Save both rendered windows for inspection without desktop screen capture.
                t_mirror = t_now
                Path(a.mirror).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(a.mirror) / "camera.jpg"), cam)
                cv2.imwrite(str(Path(a.mirror) / "board.jpg"), board_win)
            # On Windows, waitKey(1) can consume up to 15 ms of the frame budget.
            if pending_key != 255:
                key = pending_key
            else:
                key = (cv2.waitKey(30) if paused else cv2.pollKey()) & 0xFF
            pending_key = 255
            if src.is_live and (ui.pop("open", False) or key == ord("l")):
                from .guided import run_setup

                notice = run_setup(src, frame, pipe, ui)
                saved_until = time.perf_counter() + 5
                box, editor = ScanBox(), CornerEditor()
                paused, rewind = False, None
                continue
            if key in (ord("q"), 27):
                break
            elif (
                src.is_live
                and (ui.pop("record", False) or key == ord("v"))
                or recorder is not None
                and recorder.error
            ):
                if recorder is None:
                    recorder, notice = Recorder(videos_folder()), "Recording"
                else:
                    notice, recorder = stop_recording(), None
                saved_until = time.perf_counter() + 5
            elif key == ord(" "):
                paused = not paused
            elif key == ord("d"):
                reading = not reading
                line["centre"] = None
                line_zoom = 1.0
            elif reading and key in (ord(","), ord(".")):
                line["centre"] = step_line(framed, line["centre"], 1 if key == ord(".") else -1)
            elif reading and key in (ord("-"), ord("+"), ord("=")):
                line_zoom = min(4.0, max(0.5, line_zoom * (0.8 if key == ord("-") else 1.25)))
            elif key == ord("h"):
                details = not details
            elif key == ord("b"):
                compare = not compare
                rewind = None
            elif key == ord("r"):
                pipe.reset()
            elif key == ord("a"):
                pipe.clear_corners()
            elif key == ord("m"):
                pipe.set_method(METHOD_ORDER[(METHOD_ORDER.index(pipe.finder.method) + 1) % 3])
            elif key == ord("f"):
                pipe.set_far(not pipe.finder.far)
            elif key == ord("c"):
                pipe.cleaner.preset = CLEAN_ORDER[
                    (CLEAN_ORDER.index(pipe.cleaner.preset) + 1) % len(CLEAN_ORDER)
                ]
                pipe.stable.reset()
            elif key == ord("p"):
                s.occlusion.enabled = not s.occlusion.enabled
                pipe.stable.reset()
            elif key == ord("g"):
                s.occlusion.ghost = not s.occlusion.ghost
            elif key == ord("[") and pipe.history is not None and pipe.history.items:
                compare = False
                rewind = len(pipe.history.items) - 1 if rewind is None else max(0, rewind - 1)
            elif key == ord("]") and rewind is not None:
                rewind = None if rewind + 1 >= len(pipe.history.items) else rewind + 1
            elif key == ord("e") and pipe.history is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                print(
                    "saved",
                    _export_pdf(pipe, r, out_dir / f"lecture-{time.strftime('%Y%m%d-%H%M%S')}.pdf")[
                        0
                    ],
                )
            elif key == ord("k") and r.board_view is not None:
                # Export only the clean board, excluding comparisons, overlays and controls.
                scan = pipe.stable.board if s.occlusion.enabled else r.board_clean
                if rewind is not None and hist is not None and hist.items:
                    scan = hist.image(rewind)
                notice = "No board available"
                saved_until = t_now + 2.5
                if scan is not None:
                    dest = out_dir / f"board-{time.time_ns()}.png"
                    try:
                        out_dir.mkdir(parents=True, exist_ok=True)
                        notice = "Board saved" if cv2.imwrite(str(dest), scan) else "Save failed"
                        if notice == "Board saved":
                            print("saved", dest)
                            if hist is not None and rewind is None:
                                hist.add(scan, "manual")
                    except (OSError, cv2.error) as exc:
                        notice = "Save failed"
                        print(exc, file=sys.stderr)
            elif key == ord("s") and r is not None and r.board_view is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                cv2.imwrite(str(out_dir / f"{stamp}_camera.jpg"), frame)
                if r.board_raw is not None:
                    cv2.imwrite(str(out_dir / f"{stamp}_board_raw.png"), r.board_raw)
                scan = pipe.stable.board if s.occlusion.enabled else r.board_clean
                cv2.imwrite(str(out_dir / f"{stamp}_board.png"), scan)
                if pipe.history is not None and pipe.stable.board is not None:
                    pipe.history.add(pipe.stable.board, "manual")
                print("saved", out_dir / f"{stamp}_board.png")
    finally:
        if recorder is not None:
            stop_recording()
        src.release()
        pipe.close()
        if srv is not None:
            srv.stop()
        if not a.headless:
            cv2.destroyAllWindows()
        if log:
            fh.close()
    if a.headless:
        print(f"processed {n} frames")
    if a.pdf:
        if pipe.history is None:
            print("--pdf needs board history (history.enabled = true)", file=sys.stderr)
            return 2
        path, pages = _export_pdf(pipe, r, Path(a.pdf))
        print(
            f"wrote {path}: {pages} pages "
            f"({sum(i.kind == 'pre-erase' for i in pipe.history.items)} before an erase)"
        )
    return 0


def _export_pdf(pipe, r, path: Path) -> tuple[Path, int]:
    """Write the board history and the current board as a PDF. Return (path, pages)."""
    board = pipe.stable.board if pipe.stable.board is not None else (r.board_view if r else None)
    path.write_bytes(pipe.history.pdf_bytes(final=board))
    return path, len(pipe.history.items) + int(board is not None)


def cmd_markers(a) -> int:
    """Write the sheet with the four ArUco markers."""
    from .detect import make_marker_sheet

    page = make_marker_sheet(a.mm, a.dpi)
    cv2.imwrite(a.out, page)
    print(
        f"wrote {a.out}: A4 at {a.dpi} dpi, four {a.mm:g} mm markers (IDs 0-3). "
        "Print at 100% scale."
    )
    print(
        f"Then run with: calypso run --board <W>x<H> --marker {a.mm / 10:g} --margin <cm from edge>"
    )
    return 0


def cmd_calibrate(a) -> int:
    """Collect views of the printed sheet and compute the lens calibration."""
    from .calibrate import Collector, make_charuco_sheet

    if a.sheet:
        cv2.imwrite(a.sheet, make_charuco_sheet())
        print(f"wrote {a.sheet}: print at 100% on A4, stick it on something flat")
        return 0
    from .capture import open_source

    src = open_source(a.source, a.width, a.height, realtime=False)
    col = Collector()
    print(
        "Show the sheet from different angles and distances, filling corners too. "
        f"Need {a.views} views."
    )
    last = None
    try:
        while len(col.obj) < a.views:
            frame, fid = src.read()
            if frame is None:
                if not src.is_live:
                    break
                continue
            if fid == last:
                continue
            last = fid
            kept = col.add(frame)
            if kept:
                print(f"  view {len(col.obj)}/{a.views}")
            if not a.headless:
                vis = frame.copy()
                corners, ids = col.detect(frame)
                if ids is not None:
                    cv2.aruco.drawDetectedCornersCharuco(vis, corners, ids, (0, 255, 0))
                cv2.putText(
                    vis,
                    f"views {len(col.obj)}/{a.views}  (q: stop)",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 255) if not kept else (0, 255, 0),
                    2,
                )
                cv2.imshow("Calypso calibrate", fit(vis))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        src.release()
        cv2.destroyAllWindows()
    try:
        cal = col.calibrate()
    except ValueError as e:
        print(f"calibration failed: {e}")
        return 1
    cal.save(a.out)
    k1 = cal.dist.ravel()[0]
    print(
        f"wrote {a.out}: focal {cal.K[0, 0]:.0f} px, lens k1 {k1:+.3f}, "
        f"reprojection error {cal.rms:.2f} px "
        f"over {cal.views} views"
    )
    if cal.rms > 1.0:
        print("  error over 1 px: redo with the sheet flat and sharp, in more varied positions")
    print(f"use it with: calypso --calibration {a.out}")
    return 0


def cmd_record(a) -> int:
    """Record a test clip at the resolution of the camera with a live preview."""
    from .capture import open_source

    src = open_source(a.source, a.width, a.height)
    f, last = src.read()
    while f is None:
        time.sleep(0.01)
        f, last = src.read()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (f.shape[1], f.shape[0]))
    t0, n = time.monotonic(), 0
    print(f"recording {f.shape[1]}x{f.shape[0]} to {a.out} for {a.seconds:g} s (q stops early)")
    try:
        while time.monotonic() - t0 < a.seconds:
            f, fid = src.read()
            if f is None or fid == last:
                cv2.waitKey(1)
                continue
            last = fid
            # Repeat or drop frames to maintain the recording rate.
            while n < (time.monotonic() - t0) * a.fps:
                vw.write(f)
                n += 1
            cv2.imshow("Calypso - recording (q to stop)", fit(f))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        vw.release()
        src.release()
        cv2.destroyAllWindows()
    print(f"wrote {n} frames ({n / a.fps:.1f} s)")
    return 0


def cmd_mark(a) -> int:
    """Mark the true corners of a test clip."""
    from .mark import run

    return run(a.video, a.toml, a.frame)


def cmd_models(a) -> int:
    """Download the person segmentation model."""
    from .person import download_model

    print("saved", download_model())
    return 0


def cmd_demo(a):
    """Practise the calibration without a camera."""
    from .guided import run_demo

    return run_demo()


def cmd_info(a) -> int:
    """Show the versions and the active backend."""
    import numpy

    print(f"Calypso {__version__}")
    print(f"core backend: {BACKEND} ({BACKEND_INFO})")
    print(f"OpenCV {cv2.__version__}, NumPy {numpy.__version__}, Python {sys.version.split()[0]}")
    try:
        import mediapipe

        print(f"MediaPipe {mediapipe.__version__} (person segmentation available)")
    except ImportError:
        print("MediaPipe not installed (optional: uv run poe install-person)")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the selected command."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0].startswith("-"):
        argv = ["run", *argv]
    if argv[0] == "export":  # alias: run --headless --pdf
        argv = ["run", "--headless", *argv[1:]]
        if "--pdf" not in argv:
            argv += ["--pdf", "lecture.pdf"]
    ap = argparse.ArgumentParser(
        prog="calypso", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="live view (default)")
    r.add_argument(
        "--source",
        help="camera index (0, 1) or name (realsense, macbook), video file, image or stream URL",
    )
    r.add_argument("--width", type=int, help="requested camera width in pixels")
    r.add_argument("--height", type=int, help="requested camera height in pixels")
    r.add_argument(
        "--preset", default="classroom", help="classroom | far | glare | no-markers | vr"
    )
    r.add_argument("--config", help="TOML settings file")
    r.add_argument("--board", help="measured board size in cm, e.g. 120x90")
    r.add_argument("--marker", type=float, help="printed marker side in cm")
    r.add_argument("--margin", type=float, help="marker distance from the board edges in cm")
    r.add_argument("--method", choices=METHOD_ORDER)
    r.add_argument("--far", action="store_true", help="far camera mode")
    r.add_argument("--clean", choices=CLEAN_ORDER)
    r.add_argument("--no-person", action="store_true", help="turn off person removal")
    r.add_argument("--no-ghost", action="store_true", help="hide the translucent presenter")
    r.add_argument(
        "--segmenter",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="use local MediaPipe segmentation (automatic on live sources without a config)",
    )
    r.add_argument("--size", type=int, help="board image long side in px (default 1600)")
    r.add_argument("--serve", action="store_true", help="web viewer for phones and the headset")
    r.add_argument("--port", type=int, help="viewer port (default 8000)")
    r.add_argument("--host", help="viewer address to listen on (default 0.0.0.0)")
    r.add_argument("--cert", help="HTTPS certificate (PEM), needed for VR over Wi-Fi")
    r.add_argument("--key", help="HTTPS private key (PEM)")
    r.add_argument(
        "--no-auto-calibrate",
        action="store_true",
        help="do not measure the lens from the board while it moves",
    )
    r.add_argument(
        "--calibration", help="camera JSON from `calypso calibrate` (undistort, exact K)"
    )
    r.add_argument("--headless", action="store_true", help="no windows (for recorded clips)")
    r.add_argument("--log", help="write a per-frame CSV log")
    r.add_argument("--mirror", help="save both windows as shown to this folder once a second")
    r.add_argument("--loop", action="store_true", help="loop a video file")
    r.add_argument("--pdf", help="at the end, write the board history as a PDF")
    r.add_argument("--max-frames", type=int, default=0)
    r.set_defaults(fn=cmd_run)
    m = sub.add_parser("markers", help="write a printable sheet of corner markers")
    m.add_argument("--mm", type=float, default=60.0, help="marker side in mm (default 60)")
    m.add_argument("--dpi", type=int, default=300)
    m.add_argument("--out", default="calypso_markers.png")
    m.set_defaults(fn=cmd_markers)
    rc = sub.add_parser("record", help="record a test clip from the camera")
    rc.add_argument("--out", required=True)
    rc.add_argument("--seconds", type=float, default=40)
    rc.add_argument("--source", default="0")
    rc.add_argument("--width", type=int, default=1920)
    rc.add_argument("--height", type=int, default=1080)
    rc.add_argument("--fps", type=float, default=30)
    rc.set_defaults(fn=cmd_record)
    k = sub.add_parser("mark", help="click the true board corners on a test clip")
    k.add_argument("video")
    k.add_argument("--toml", default="clips/clips.toml", help="where the corners are saved")
    k.add_argument("--frame", type=int, default=0, help="frame to start on")
    k.set_defaults(fn=cmd_mark)
    cb = sub.add_parser("calibrate", help="measure the camera's lens with a printed ChArUco sheet")
    cb.add_argument("--sheet", help="write the printable sheet to this PNG and stop")
    cb.add_argument("--source", default="0", help="camera index or a video of the sheet")
    cb.add_argument("--views", type=int, default=15, help="views to collect (default 15)")
    cb.add_argument("--out", default="camera.json")
    cb.add_argument("--width", type=int, default=1920)
    cb.add_argument("--height", type=int, default=1080)
    cb.add_argument("--headless", action="store_true")
    cb.set_defaults(fn=cmd_calibrate)
    sub.add_parser("models", help="download the optional person-segmentation model").set_defaults(
        fn=cmd_models
    )
    sub.add_parser(
        "calibration-demo", help="practise 15 simulated poses without a camera or files"
    ).set_defaults(fn=cmd_demo)
    sub.add_parser("info", help="versions and C++ core status").set_defaults(fn=cmd_info)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except KeyboardInterrupt:  # Treat Ctrl-C as normal termination of a live run
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
