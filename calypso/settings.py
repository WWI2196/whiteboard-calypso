"""All of Calypso's settings in one place, with named presets.

Settings come from (later wins): the defaults below -> a preset -> a TOML file
(`--config calypso.toml`) -> command-line flags. Every value is checked when loaded, so a
typo fails with a clear message instead of a strange result later.

Example calypso.toml:

    preset = "classroom"
    [board]
    size_cm = "180x120"
    marker_cm = 15
    margin_cm = 3
    [clean]
    preset = "dark"
"""
from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .geometry import BoardModel


@dataclass
class BoardSettings:
    """The real board, if somebody measured it."""
    size_cm: str | None = None     # Measured dimensions, for example 120x90, enable fixed aspect and two-marker tracking
    marker_cm: float = 6.0         # printed marker side
    margin_cm: float = 2.0         # Inset from the board edges
    aspect: float | None = None    # Fixed width-to-height ratio

    def model(self) -> BoardModel | None:
        """The measured board, or None."""
        return BoardModel.parse(self.size_cm, self.marker_cm, self.margin_cm) if self.size_cm else None


@dataclass
class DetectSettings:
    """Finding the board."""
    method: str = "auto"           # auto (markers, else edges) | aruco | edges
    far: bool = False              # far camera mode: tiny boards and markers
    min_area_frac: float = 0.03    # smallest board, as a fraction of the frame (normal mode)
    work_width: int = 640          # edge search resolution
    edge_step: float = 12.0        # Minimum luminance step across a board edge
    min_markers: int = 2           # with a measured board, markers needed


@dataclass
class TrackSettings:
    """Keeping the corners steady (see Tracker in track.py)."""
    jump_frac: float = 0.04
    confirm: int = 5
    alpha_still: float = 0.15
    alpha_move: float = 0.6
    hold_frames: int = 150
    monitor: bool = True           # watch for a covered or bumped camera
    fixed_camera: bool = True      # On a fixed camera, treat a shrinking board outline as occlusion


@dataclass
class OcclusionSettings:
    """The person in front of the board."""
    enabled: bool = True           # Preserve saved writing behind foreground objects
    ghost: bool = True             # Show a translucent presenter outline over the board
    still_seconds: float = 1.0
    object_seconds: float = 3.0
    segmenter: bool = False        # also use MediaPipe person segmentation (extra install)


@dataclass
class CleanSettings:
    """The look of the clean board."""
    preset: str = "natural"        # natural | scan | colour | mono | dark | divide | blackhat | adaptive | raw
    glare_ratio: float = 1.12
    sat_weight: float = 0.7
    stack_frames: int = 1          # average this many still frames before cleaning (far: 4)
    deblur: bool = True            # Average eight frames and deblur when the board is below half the output size


@dataclass
class OutputSettings:
    """Size of the flat board picture, and where captures are saved."""
    long_side: int = 1600          # rectified board size along its long side, px
    snapshots: str = "captures"


@dataclass
class HistorySettings:
    """Saved boards."""
    enabled: bool = True           # keep saved board states (rewind, pre-erase, PDF)
    every_seconds: float = 30.0    # periodic snapshot, if the board changed
    erase_fraction: float = 0.5    # Regional ink loss that triggers an erase event
    max_items: int = 300           # Maximum number of snapshots, at about 0.3 MB each


@dataclass
class ServeSettings:
    """The web viewer."""
    enabled: bool = False          # web viewer for phones and the headset (--serve)
    host: str = "0.0.0.0"          # 0.0.0.0 = reachable from the local network
    port: int = 8000
    quality: int = 93              # JPEG quality sent to viewers
    certfile: str | None = None    # HTTPS (needed for WebXR on a LAN address)
    keyfile: str | None = None


@dataclass
class CameraSettings:
    """Which camera, which size, and its calibration."""
    source: str = "0"
    width: int = 1920
    height: int = 1080
    calibration: str | None = None   # Calibration JSON supplies camera intrinsics and lens distortion
    auto_calibrate: bool = True      # Estimate focal length from changes in the board pose when calibration is unavailable


@dataclass
class Settings:
    """All settings together."""
    camera: CameraSettings = field(default_factory=CameraSettings)
    board: BoardSettings = field(default_factory=BoardSettings)
    detect: DetectSettings = field(default_factory=DetectSettings)
    track: TrackSettings = field(default_factory=TrackSettings)
    occlusion: OcclusionSettings = field(default_factory=OcclusionSettings)
    clean: CleanSettings = field(default_factory=CleanSettings)
    output: OutputSettings = field(default_factory=OutputSettings)
    serve: ServeSettings = field(default_factory=ServeSettings)
    history: HistorySettings = field(default_factory=HistorySettings)
    preset: str = "classroom"

    def validate(self) -> "Settings":
        """Check every value now, so that a wrong one gives a clear message and not a crash later."""
        _check(self.camera.width > 0 and self.camera.height > 0, "camera dimensions must be positive")
        _check(self.detect.method in ("auto", "aruco", "edges"), "detect.method must be auto, aruco or edges")
        _check(self.clean.preset in ("natural", "scan", "colour", "faint", "mono", "dark", "divide", "blackhat", "adaptive", "raw"),
               "clean.preset must be natural, scan, colour, faint, mono, dark, divide, blackhat, adaptive or raw")
        _check(0.0005 <= self.detect.min_area_frac <= 0.9, "detect.min_area_frac must be in 0.0005..0.9")
        _check(160 <= self.detect.work_width <= 3840, "detect.work_width must be in 160..3840")
        _check(2 <= self.detect.min_markers <= 4, "detect.min_markers must be 2, 3 or 4")
        _check(200 <= self.output.long_side <= 4096, "output.long_side must be in 200..4096")
        _check(self.occlusion.still_seconds > 0 and self.occlusion.object_seconds > 0,
               "occlusion times must be positive")
        _check(1 <= self.clean.stack_frames <= 16, "clean.stack_frames must be in 1..16")
        _check(self.history.every_seconds > 0, "history.every_seconds must be positive")
        _check(0.05 <= self.history.erase_fraction <= 1, "history.erase_fraction must be in 0.05..1")
        _check(self.history.max_items >= 2, "history.max_items must be at least 2")
        _check(0 <= self.serve.port <= 65535, "serve.port must be in 0..65535")
        _check(10 <= self.serve.quality <= 100, "serve.quality must be in 10..100")
        _check(not self.serve.keyfile or bool(self.serve.certfile), "serve.keyfile needs serve.certfile")
        _check(self.board.aspect is None or 0.2 < self.board.aspect < 5, "board.aspect must be in 0.2..5")
        _check(not self.camera.calibration or Path(self.camera.calibration).is_file(),
               f"camera.calibration: no such file {self.camera.calibration}")
        if self.board.size_cm:
            try:
                m = self.board.model()
            except ValueError:
                raise ValueError(f"board.size_cm must look like 120x90, got {self.board.size_cm!r}")
            _check(m.width > 2 * (m.marker + m.margin) and m.height > 2 * (m.marker + m.margin),
                   "board too small for its markers; check size_cm, marker_cm and margin_cm")
        return self


def _check(ok: bool, msg: str) -> None:
    """Stop with this message if something is wrong."""
    if not ok:
        raise ValueError(msg)


PRESETS: dict[str, dict] = {
    # A normal classroom: camera 1-4 m away, markers if present, else edges.
    "classroom": {},
    # Distant camera with small boards and markers. Search near the last board at higher resolution.
    "far": {"detect": {"far": True}, "output": {"long_side": 1600}, "clean": {"stack_frames": 4}},
    # Strong window or ceiling-light reflections on the board.
    "glare": {"clean": {"glare_ratio": 1.06}},
    # A board without printed markers.
    "no-markers": {"detect": {"method": "edges"}},
    # For handheld paper, track motion immediately and disable fixed-camera and presenter checks.
    "paper": {"detect": {"method": "edges"},
              "track": {"fixed_camera": False, "monitor": False, "confirm": 2, "alpha_move": 0.8,
                        "hold_frames": 15},
              "occlusion": {"enabled": False, "ghost": False}},
    # Share the camera's colour enhancement with the headset by default.
    # A dark background remains available through --clean dark.
    "vr": {"detect": {"method": "edges"},
           "occlusion": {"ghost": False}},
}


def merge(s: Settings, overrides: dict) -> Settings:
    """Apply a nested dict of overrides onto settings, rejecting unknown keys."""
    for key, val in overrides.items():
        if not hasattr(s, key):
            raise ValueError(f"unknown setting {key!r}")
        cur = getattr(s, key)
        if dataclasses.is_dataclass(cur):
            if not isinstance(val, dict):
                raise ValueError(f"[{key}] must be a table of settings")
            for k, v in val.items():
                if not hasattr(cur, k):
                    raise ValueError(f"unknown setting {key}.{k}")
                setattr(cur, k, v)
        else:
            setattr(s, key, val)
    return s


def load(preset: str = "classroom", config: str | Path | None = None) -> Settings:
    """Start with the preset, then put the values of the settings file on top."""
    data: dict = {}
    if config:
        with open(config, "rb") as fh:
            data = tomllib.load(fh)
    preset = data.pop("preset", preset)
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {', '.join(PRESETS)}")
    s = merge(Settings(preset=preset), PRESETS[preset])
    return merge(s, data).validate()
