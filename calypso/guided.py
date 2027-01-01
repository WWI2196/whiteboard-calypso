"""Guided camera calibration in the desktop window, with the collector of calibrate.py."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .calibrate import Calibration, Collector, charuco_board

# Centre in preview coordinates, width fraction, yaw, pitch.
POSES = [
    ("Centre the sheet", 0.5, 0.5, 0.49, 0, 0),
    ("Top left", 0.225, 0.30, 0.385, 0, 0),
    ("Top centre", 0.5, 0.30, 0.385, 0, 0),
    ("Top right", 0.775, 0.30, 0.385, 0, 0),
    ("Right edge", 0.775, 0.5, 0.385, 0, 0),
    ("Bottom right", 0.775, 0.70, 0.385, 0, 0),
    ("Bottom centre", 0.5, 0.70, 0.385, 0, 0),
    ("Bottom left", 0.225, 0.70, 0.385, 0, 0),
    ("Left edge", 0.225, 0.5, 0.385, 0, 0),
    ("Left edge closer", 0.48, 0.5, 0.55, -32, 0),
    ("Right edge closer", 0.52, 0.5, 0.55, 32, 0),
    ("Top edge closer", 0.39, 0.49, 0.53, 0, 32),
    ("Bottom edge closer", 0.61, 0.51, 0.53, 0, -32),
    ("Move closer", 0.5, 0.5, 0.70, 0, 0),
    ("Move farther away", 0.5, 0.5, 0.30, 0, 0),
]
INK, TEAL, MUTED = (52, 43, 32), (99, 105, 0), (105, 95, 86)
ENTER = (10, 13)


@lru_cache(maxsize=15)
def example(index):
    """Project an A4 target into a 16:9 reference frame for the given pose."""
    _, x, y, s, yaw, pitch = POSES[index]
    page = np.full((840, 1188), 255, np.uint8)
    page[120:720, 174:1014] = charuco_board().generateImage((840, 600))
    u, v = np.float32([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]).T
    v = v * 210 / 297
    a, b = np.deg2rad([yaw, pitch])
    k = s * 960 / (1 + s * (v * np.sin(b) - u * np.sin(a)))
    dst = np.float32([x * 960 + k * u * np.cos(a), y * 540 + k * v * np.cos(b)]).T.copy()
    src = np.float32([[0, 0], [1188, 0], [1188, 840], [0, 840]])
    projected = cv2.warpPerspective(
        page, cv2.getPerspectiveTransform(src, dst), (960, 540), borderValue=222
    )
    return cv2.cvtColor(projected, cv2.COLOR_GRAY2BGR)


def profile_dir(source, size):
    """Return the folder for calibrations of a camera at a picture size."""
    # A stream URL may contain credentials. Never store it in a filename.
    key = source if source.isdecimal() else hashlib.sha256(source.encode()).hexdigest()[:16]
    return Path.home() / ".calypso" / "cameras" / key / f"{size[0]}x{size[1]}"


def valid(cal, size):
    """Return whether a calibration is complete and matches the picture size."""
    return (
        cal.image_size == size
        and cal.K.shape == (3, 3)
        and np.isfinite(cal.K).all()
        and np.all(cal.K.diagonal() > 0)
        and np.allclose(cal.K[2], (0, 0, 1))
        and cal.views >= 4
        and cal.dist.size in (4, 5, 8, 12, 14)
        and np.isfinite(cal.dist).all()
        and np.isfinite(cal.rms)
        and cal.rms >= 0
    )


def profiles(folder, size):
    """Return all valid calibrations in a folder, newest first."""
    for path in sorted(folder.glob("*.json"), reverse=True):
        if path.name == "preferences.json":
            continue
        try:
            cal = Calibration.load(path)
            if valid(cal, size):
                yield path, cal
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            continue


def save(folder, cal):
    """Write a calibration to a new file. A temporary name prevents incomplete files."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f.json")
    tmp = path.with_suffix(".tmp")
    cal.save(tmp)
    tmp.replace(path)
    return path


def profile_label(name):
    """Return the local capture time of a profile, or its custom file name."""
    try:
        date = datetime.strptime(Path(name).stem, "%Y-%m-%d_%H-%M-%S_%f")
    except ValueError:
        return name
    return date.strftime("%Y-%m-%d   %H:%M:%S") + "   /   " + date.strftime("%f")


def preference(folder):
    """Return the selected profile. A missing or invalid selection is never replaced silently."""
    try:
        state = json.loads((folder / "preferences.json").read_text())
        enabled, name = state["auto"], state["selected"]
        if type(enabled) is bool and (name is None or isinstance(name, str)):
            return enabled, name
    except FileNotFoundError:
        return True, None
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return False, None


def remember(folder, enabled, name):
    """Save the selected calibration and whether it is loaded automatically."""
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=folder, delete=False) as tmp:
        json.dump({"auto": enabled, "selected": name}, tmp)
    Path(tmp.name).replace(folder / "preferences.json")


def restore_profile(pipe, device, size, *, initial):
    """Load the saved calibration before the first frame of a new camera or resolution."""
    if initial and pipe.calibration is not None:
        return "Using explicit lens calibration"
    if not initial:
        pipe.set_calibration(None, None)
    if device and device.key:
        folder = profile_dir(device.key, size)
        enabled, name = preference(folder)
        if enabled and name:
            for path, cal in profiles(folder, size):
                if path.name == name:
                    pipe.set_calibration(cal, str(path))
                    return f"Calibration loaded   {path.stem}   {cal.rms:.3f} px"
            return "Saved calibration unavailable. Check Settings."
    return "" if initial else "Input changed. Lens correction off."


def label(canvas, text, x, y, scale=0.53, colour=INK, width=920):
    """Draw text at a size that fits the given width."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    length = cv2.getTextSize(text, font, scale, 1)[0][0]
    cv2.putText(
        canvas, text, (x, y), font, scale * min(1, width / max(length, 1)), colour, 1, cv2.LINE_AA
    )


class Setup:
    """Calibration screen with manual capture.

    A profile is returned only after it was saved or selected successfully.
    """

    def __init__(self, source, size, active, *, demo=False, device=None, active_path=None):
        """Open the calibration screen for a camera and a picture size."""
        self.demo = demo
        self.practice = None
        self.size = size
        self.verified = not demo and device is not None and bool(device.key)
        self.folder = None if demo else profile_dir(device.key if self.verified else source, size)
        self.auto, self.selected = preference(self.folder) if self.verified else (False, None)
        self.disabled = False
        self.active_path = str(active_path) if active_path else None
        self.active_name = Path(active_path).name if active_path else "Session profile"
        self.camera = "Camera " + source if source.isdecimal() else "Stream"
        if device:
            self.camera = device.name
        self.saved = [] if demo else list(profiles(self.folder, size))
        if self.verified:
            self.saved.extend(profiles(profile_dir(source, size), size))
        self.index = 0
        self.active = active
        self.collector = Collector()
        self.mode = "capture" if demo else "settings"
        self.message = ""
        self.result = self.path = self.job = None
        self.buttons = []

    def draw(self, frame, fresh=True):
        """Draw the screen for the current step."""
        if self.practice:
            return self.practice.draw(None)
        img = np.full((540, 960, 3), 249, np.uint8)
        self.buttons = []

        def button(x, name, key, top=476):
            """Draw one button."""
            w = 206
            cv2.rectangle(img, (x, top), (x + w, top + 41), TEAL, -1)
            label(img, name, x + 14, top + 26, 0.49, (255, 255, 255), w - 28)
            self.buttons.append((x, x + w, top, key))

        label(img, "Settings    /    Lens calibration", 24, 35, 0.72)
        if self.demo:
            label(img, "DEMO     /     Esc  Close", 710, 34, 0.52, TEAL)
            label(
                img, "Simulated images only. Nothing will be saved or applied.", 24, 62, 0.48, TEAL
            )
            fresh = True
        else:
            label(
                img,
                f"{self.camera}    {self.size[0]} x {self.size[1]}     Esc  Close",
                629,
                34,
                0.48,
                MUTED,
                307,
            )
            label(img, "Board updates paused during setup", 24, 62, 0.47, MUTED)
        if self.mode == "capture":
            n = len(self.collector.obj)
            i = n % len(POSES)
            if self.demo:
                i = min(n, len(POSES) - 1)
                frame = marked_example(i)
                label(img, f"Detected corners    /    {n} of {len(POSES)} captured", 24, 103)
            else:
                label(img, f"Live camera    /    {n} saved", 24, 103)
            hint = POSES[i][0] if self.demo or n < 15 else "Try another angle or distance"
            label(img, f"{i + 1:02d}   {hint}", 488, 103, 0.55, TEAL)
            h, w = frame.shape[:2]
            factor = min(448 / w, 252 / h)
            preview = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            ph, pw = preview.shape[:2]
            img[117:369, 24:472] = 224
            img[243 - ph // 2 : 243 - ph // 2 + ph, 248 - pw // 2 : 248 - pw // 2 + pw] = preview
            img[117:369, 488:936] = cv2.resize(example(i), (448, 252), interpolation=cv2.INTER_AREA)
            if self.demo:
                if n == len(POSES):
                    hint = "All views captured. Press F to process the simulated measurements."
                elif i < 9:
                    hint = (
                        "Face the lens and move the sheet to the position shown. "
                        "Press Enter to simulate capture."
                    )
                elif i < 13:
                    hint = (
                        "Tilt the named edge toward the lens by about 30 degrees. "
                        "Press Enter to simulate capture."
                    )
                else:
                    hint = (
                        "Change the distance while keeping the full sheet visible. "
                        "Press Enter to simulate capture."
                    )
            else:
                hint = (
                    "Hold the page still and keep all four edges visible. Aim for 15 varied views."
                )
            label(img, hint, 24, 401)
            if not self.demo or n < len(POSES):
                button(24, "Enter   Capture", 13)
            if n:
                button(244, "U   Undo last", ord("u"))
            if n >= (len(POSES) if self.demo else 4):
                button(464, "F   Finish", ord("f"))
        elif self.mode == "processing":
            label(img, "Processing camera measurements...", 24, 230, 0.75, TEAL)
        else:
            if self.mode == "settings":
                cal = None
                title = "Active calibration" if self.active is not None else "Lens correction off"
                label(img, title, 24, 107, 0.64, TEAL)
                if self.active is not None:
                    label(img, self.active_name, 24, 134, 0.45, MUTED, 550)
                    if profile_label(self.active_name) != self.active_name:
                        label(
                            img,
                            profile_label(self.active_name).split("   /")[0],
                            267,
                            107,
                            0.48,
                            MUTED,
                            300,
                        )
                    k = self.active.K
                    label(img, f"fx  {k[0, 0]:.3f}    fy  {k[1, 1]:.3f} px", 24, 173)
                    label(img, f"cx  {k[0, 2]:.3f}    cy  {k[1, 2]:.3f} px", 24, 201)
                    terms = [
                        "k1",
                        "k2",
                        "p1",
                        "p2",
                        "k3",
                        "k4",
                        "k5",
                        "k6",
                        "s1",
                        "s2",
                        "s3",
                        "s4",
                        "tauX",
                        "tauY",
                    ]
                    for j, value in enumerate(self.active.dist.ravel()):
                        label(
                            img,
                            f"{terms[j]}   {value:.7g}",
                            24 + (j % 3) * 182,
                            237 + (j // 3) * 24,
                            0.46,
                            INK,
                            175,
                        )
                    label(
                        img,
                        f"{self.active.views} views     "
                        f"Reprojection error   {self.active.rms:.3f} px",
                        24,
                        367,
                        0.5,
                        TEAL,
                    )
                else:
                    label(img, "No lens correction is applied to the live board.", 24, 152)
                    label(img, "Keep the camera still and move the printed A4 sheet.", 24, 205)
                    label(img, "Press Enter to start or D to practise without paper.", 24, 235)
                cv2.line(img, (586, 88), (586, 372), (217, 216, 214), 1)
                label(img, "Saved profiles", 608, 107, 0.61)
                if self.saved:
                    path, candidate = self.saved[self.index]
                    label(
                        img,
                        f"{self.index + 1} of {len(self.saved)}    /    {path.stem}",
                        608,
                        142,
                        0.48,
                        INK,
                        325,
                    )
                    label(
                        img,
                        f"{candidate.views} views    {candidate.rms:.3f} px error",
                        608,
                        171,
                        0.48,
                        MUTED,
                    )
                    if path.parent != self.folder or not self.verified:
                        status = "Unverified input. Check camera first."
                    elif str(path) == self.active_path:
                        status = "Currently applied"
                    else:
                        status = "Press R to switch"
                    label(img, status, 608, 205, 0.48, TEAL, 325)
                    label(img, "Check the lens and zoom match.", 608, 237, 0.47, MUTED)
                    button(244, "R   Use selected", ord("r"))
                    if len(self.saved) > 1:
                        button(464, "Tab   Next profile", 9)
                else:
                    label(img, "No matches at this resolution.", 608, 149, 0.48, MUTED)
                if self.verified:
                    button(24, "A   Auto-load   " + ("On" if self.auto else "Off"), ord("a"), 384)
                    if self.selected:
                        label(
                            img,
                            "Startup profile" if self.auto else "Remembered (auto-load off)",
                            608,
                            292,
                            0.47,
                            MUTED,
                        )
                        label(img, profile_label(self.selected), 608, 320, 0.49, INK, 325)
                else:
                    label(img, "Manual selection only. No stable camera ID.", 24, 409, 0.48, MUTED)
                if self.active is not None or self.selected:
                    button(464, "X   Disable correction", ord("x"), 384)
                button(24, "Enter   New calibration", 13)
                button(730, "D   Try demo", ord("d"))
            else:
                cal = self.result
                if self.demo:
                    label(
                        img,
                        "Practice complete. These values describe the simulated lens only.",
                        24,
                        155,
                        0.65,
                        TEAL,
                    )
                    label(
                        img,
                        "The error measures how closely the model fits the detected corners.",
                        24,
                        200,
                    )
                    button(24, "Enter   Close", 13)
                    button(244, "D   Replay", ord("d"))
                elif self.mode == "review":
                    label(
                        img,
                        "High error. Add more varied views or explicitly accept this result.",
                        24,
                        155,
                        0.6,
                    )
                    button(24, "Enter   Add views", 13)
                    button(244, "Y   Accept anyway", ord("y"))
                else:
                    label(
                        img,
                        "Calibration saved. Return to the board to apply it.",
                        24,
                        155,
                        0.65,
                        TEAL,
                    )
                    button(24, "Enter   Return", 13)
            if cal is not None:
                k = cal.K
                label(
                    img,
                    f"{cal.views} views     Reprojection error   {cal.rms:.3f} px",
                    24,
                    280,
                    0.62,
                    TEAL,
                )
                label(
                    img,
                    f"Focal length   {k[0, 0]:.1f}, {k[1, 1]:.1f} px      Optical centre   "
                    f"{k[0, 2]:.1f}, {k[1, 2]:.1f} px",
                    24,
                    320,
                )
                label(
                    img,
                    "Distortion   " + "    ".join(f"{v:.5f}" for v in cal.dist.ravel()),
                    24,
                    355,
                )
        label(
            img,
            self.message if fresh else "Waiting for a fresh camera frame...",
            24,
            445,
            0.51,
            TEAL,
        )
        return img

    def click(self, x, y):
        """Return the key of the button at a position."""
        if self.practice:
            return self.practice.click(x, y)
        return next(
            (
                key
                for left, right, top, key in self.buttons
                if left <= x <= right and top <= y <= top + 41
            ),
            None,
        )

    def store(self):
        """Save the completed calibration."""
        if self.demo:
            raise RuntimeError("Demo profiles cannot be saved")
        try:
            self.path = save(self.folder, self.result)
        except OSError:
            self.mode = "capture"
            self.message = (
                "Could not save. Check available space and permissions, then press F to retry."
            )
        else:
            self.mode = "done"
            self.message = "Saved in " + str(self.folder)

    def step(self, key, frame, executor):
        """Process one key or button."""
        if self.practice:
            if self.practice.step(key, None, executor):
                self.practice = None
            return False
        if self.demo:
            if self.mode == "done" and key == ord("d"):
                self.collector = Collector()
                self.mode, self.result, self.job = "capture", None, None
                self.message = ""
                return False
            if self.mode == "capture":
                n = len(self.collector.obj)
                frame = example(n) if n < len(POSES) else None
                if key == ord("f") and n < len(POSES):
                    self.message = "Complete all 15 practice views before processing."
                    return False
        if key in (27, ord("q")) or self.mode == "done" and key in ENTER:
            return True
        if self.mode == "settings":
            if key == ord("a") and self.verified:
                try:
                    remember(self.folder, not self.auto, self.selected)
                except OSError:
                    self.message = "Could not save the auto-load preference."
                else:
                    self.auto = not self.auto
                    self.message = (
                        "Auto-load changed for future sessions. Current correction unchanged."
                    )
            elif key == ord("x") and (self.active is not None or self.selected):
                try:
                    if self.verified:
                        remember(self.folder, self.auto, None)
                except OSError:
                    self.message = "Could not clear the startup selection."
                else:
                    self.disabled = True
                    return True
            elif key == ord("d"):
                self.practice = practice_session()
            elif key in ENTER:
                self.mode = "capture"
            elif self.saved and key == 9:
                self.index = (self.index + 1) % len(self.saved)
            elif self.saved and key == ord("r"):
                self.path, self.result = self.saved[self.index]
                return True
        elif self.mode == "capture":
            c = self.collector
            if key in ENTER and frame is not None:
                try:
                    accepted = c.add(frame)
                except cv2.error:
                    accepted = False
                if accepted and self.demo:
                    self.message = ""
                    return False
                self.message = (
                    "Captured. Change the pose."
                    if accepted
                    else "View not added. Check focus, show the full grid or change the angle more."
                )
            elif key == ord("u") and c.obj:
                c.undo()
                self.message = "Removed the last view."
            elif key == ord("f"):
                if len(c.obj) < 4:
                    self.message = "At least four distinct views are required. Aim for 15."
                else:
                    self.mode, self.message = "processing", ""
                    self.job = executor.submit(c.calibrate)
        elif self.mode == "processing" and self.job.done():
            try:
                self.result = self.job.result()
                if not valid(self.result, self.size):
                    raise ValueError
            except (cv2.error, ValueError):
                self.mode = "capture"
                self.message = "Could not fit a lens model. Add sharper views with more tilt."
            else:
                if self.demo:
                    self.mode = "done"
                elif self.result.rms > 1:
                    self.mode = "review"
                else:
                    self.store()
        elif self.mode == "review":
            if key == ord("y"):
                self.store()
            elif key in ENTER:
                self.mode = "capture"
        return False


def practice_session():
    """Return a calibration session with rendered pictures, for practice without a camera."""
    return Setup("demo", example(0).shape[1::-1], None, demo=True)


@lru_cache(maxsize=2)
def marked_example(index):
    """Return a copy with marked corners. The solver receives the unmarked picture."""
    frame = example(index).copy()
    corners, ids = Collector().detect(frame)
    if ids is not None:
        for x, y in corners.reshape(-1, 2):
            cv2.circle(frame, (round(x), round(y)), 5, (74, 190, 0), -1, cv2.LINE_AA)
    return frame


def run_demo():
    """Run the practice session without a camera, a live pipeline or saved profiles."""
    setup = practice_session()
    window = "Calypso - calibration demo"
    action = None

    def click(event, x, y, flags, data):
        """Store the key of the selected button."""
        nonlocal action
        if event == cv2.EVENT_LBUTTONDOWN:
            action = setup.click(x, y)

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, click)
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            while True:
                cv2.imshow(window, setup.draw(None))
                key = cv2.waitKey(30) & 255
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if setup.step(action or key, None, worker):
                    break
                action = None
    finally:
        cv2.destroyAllWindows()
    return 0


def run_setup(src, frame, pipe, ui):
    """Run the calibration with unprocessed camera frames. Viewers keep the last board."""
    connection = ui.get("connection")
    active = pipe.undistort.cal if pipe.undistort is not None else pipe.calibration
    setup = Setup(
        pipe.s.camera.source,
        frame.shape[1::-1],
        active,
        device=connection[1] if connection else None,
        active_path=pipe.s.camera.calibration,
    )
    window = "Calypso - camera"
    ui["setup"] = setup
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            while True:
                if connection:
                    current, _, now = src.snapshot()
                    if now != connection:
                        return "Camera reconnected. Restart calibration."
                else:
                    current, _ = src.read()
                if current is not None:
                    if current.shape[1::-1] != setup.size:
                        return "Resolution changed. Restart calibration."
                    frame = current
                fresh = current is not None and src.age() < 1
                cv2.imshow(window, setup.draw(frame, fresh))
                key = cv2.waitKey(20) & 255
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return "Setup closed"
                if setup.step(ui.pop("action", None) or key, frame if fresh else None, worker):
                    break
    finally:
        ui["setup"] = None
        ui.pop("action", None)
    if setup.disabled:
        pipe.set_calibration(None, None)
        return "Lens correction disabled"
    if setup.path is None:
        return "Calibration unchanged"
    if setup.verified:
        try:
            if setup.path.parent != setup.folder:
                # Explicitly choosing a legacy input-number profile links a copy to this ID.
                setup.path = save(setup.folder, setup.result)
            remember(setup.folder, setup.auto, setup.path.name)
        except OSError:
            pipe.set_calibration(setup.result, str(setup.path))
            return "Applied for this session. Could not update the startup profile."
    pipe.set_calibration(setup.result, str(setup.path))
    print(f"Using {setup.path} ({setup.result.rms:.3f} px)")
    return f"Calibration applied   {setup.result.rms:.3f} px"
