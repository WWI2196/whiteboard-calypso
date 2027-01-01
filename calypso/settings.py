"""All settings of Calypso and the named presets.

Later sources override earlier ones: the defaults below, a preset, a TOML file (`--config
calypso.toml`) and the command line. Every value is checked when it is loaded, so an error produces
a clear message.

Example of calypso.toml:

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
    """Dimensions of the physical board, when they are known."""

    # Measured width and height, such as 120x90, enable tracking with two markers.
    size_cm: str | None = None
    marker_cm: float = 6.0  # Side length of a printed marker
    margin_cm: float = 2.0  # Inset from the board edges
    aspect: float | None = None  # Fixed width-to-height ratio

    def model(self) -> BoardModel | None:
        """Return the measured board, or None."""
        return (
            BoardModel.parse(self.size_cm, self.marker_cm, self.margin_cm) if self.size_cm else None
        )


@dataclass
class DetectSettings:
    """Board detection."""

    method: str = "auto"  # auto (markers, else edges) | aruco | edges
    far: bool = False  # Search for distant boards and smaller markers
    min_area_frac: float = 0.03  # Minimum board area as a fraction of the frame
    work_width: int = 640  # Edge search width in pixels
    edge_step: float = 12.0  # Minimum luminance step across a board edge
    min_markers: int = 2  # Minimum visible markers with a measured board


@dataclass
class TrackSettings:
    """Corner tracking. The values are explained in the Tracker class in track.py."""

    jump_frac: float = 0.04
    confirm: int = 5
    alpha_still: float = 0.15
    alpha_move: float = 0.6
    hold_frames: int = 150
    monitor: bool = True  # Detect a covered or moved camera
    fixed_camera: bool = True  # On a fixed camera, treat a shrinking board outline as occlusion


@dataclass
class OcclusionSettings:
    """Handling of a person in front of the board."""

    enabled: bool = True  # Preserve saved writing behind foreground objects
    ghost: bool = True  # Show a translucent person outline over the board
    still_seconds: float = 1.0
    object_seconds: float = 3.0
    segmenter: bool = False  # Enable the optional MediaPipe model


@dataclass
class CleanSettings:
    """Appearance of the clean board."""

    preset: str = (
        "natural"  # natural | scan | colour | mono | dark | divide | blackhat | adaptive | raw
    )
    glare_ratio: float = 1.12
    sat_weight: float = 0.7
    stack_frames: int = 1  # Frame averaging before cleaning, four samples in far mode
    deblur: bool = True  # Deblur boards captured below half the output size


@dataclass
class OutputSettings:
    """Size of the rectified board and the location of saved files."""

    long_side: int = 1600  # Long side of the rectified board in pixels
    snapshots: str = "captures"


@dataclass
class HistorySettings:
    """Saved board states."""

    enabled: bool = True  # Keep snapshots for rewind and PDF export
    every_seconds: float = 30.0  # Interval between snapshots when the board changes
    erase_fraction: float = 0.5  # Regional ink loss that triggers an erase event
    max_items: int = 300  # Maximum number of snapshots, at about 0.3 MB each


@dataclass
class ServeSettings:
    """Web viewer."""

    enabled: bool = False  # Enable the web viewer (`--serve`)
    host: str = "0.0.0.0"  # Listen on all network interfaces
    port: int = 8000
    quality: int = 93  # JPEG quality for the web viewer
    certfile: str | None = None  # HTTPS certificate used for network WebXR
    keyfile: str | None = None


@dataclass
class CameraSettings:
    """Camera selection, resolution and calibration."""

    source: str = "0"
    width: int = 1920
    height: int = 1080
    calibration: str | None = (
        None  # Calibration JSON supplies camera intrinsics and lens distortion
    )
    auto_calibrate: bool = (
        True  # Estimate focal length from changes in the board pose when calibration is unavailable
    )


@dataclass
class Settings:
    """All settings, grouped by task."""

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

    def validate(self) -> Settings:
        """Check every value and raise an error that names the invalid setting."""
        _check(
            self.camera.width > 0 and self.camera.height > 0, "camera dimensions must be positive"
        )
        _check(
            self.detect.method in ("auto", "aruco", "edges"),
            "detect.method must be auto, aruco or edges",
        )
        _check(
            self.clean.preset
            in (
                "natural",
                "scan",
                "colour",
                "faint",
                "mono",
                "dark",
                "divide",
                "blackhat",
                "adaptive",
                "raw",
            ),
            "clean.preset must be natural, scan, colour, faint, mono, dark, divide, blackhat, "
            "adaptive or raw",
        )
        _check(
            0.0005 <= self.detect.min_area_frac <= 0.9,
            "detect.min_area_frac must be in 0.0005..0.9",
        )
        _check(160 <= self.detect.work_width <= 3840, "detect.work_width must be in 160..3840")
        _check(2 <= self.detect.min_markers <= 4, "detect.min_markers must be 2, 3 or 4")
        _check(200 <= self.output.long_side <= 4096, "output.long_side must be in 200..4096")
        _check(
            self.occlusion.still_seconds > 0 and self.occlusion.object_seconds > 0,
            "occlusion times must be positive",
        )
        _check(1 <= self.clean.stack_frames <= 16, "clean.stack_frames must be in 1..16")
        _check(self.history.every_seconds > 0, "history.every_seconds must be positive")
        _check(
            0.05 <= self.history.erase_fraction <= 1, "history.erase_fraction must be in 0.05..1"
        )
        _check(self.history.max_items >= 2, "history.max_items must be at least 2")
        _check(0 <= self.serve.port <= 65535, "serve.port must be in 0..65535")
        _check(10 <= self.serve.quality <= 100, "serve.quality must be in 10..100")
        _check(
            not self.serve.keyfile or bool(self.serve.certfile),
            "serve.keyfile needs serve.certfile",
        )
        _check(
            self.board.aspect is None or 0.2 < self.board.aspect < 5,
            "board.aspect must be in 0.2..5",
        )
        _check(
            not self.camera.calibration or Path(self.camera.calibration).is_file(),
            f"camera.calibration: no such file {self.camera.calibration}",
        )
        if self.board.size_cm:
            try:
                m = self.board.model()
            except ValueError:
                raise ValueError(
                    f"board.size_cm must look like 120x90, got {self.board.size_cm!r}"
                ) from None
            _check(
                m.width > 2 * (m.marker + m.margin) and m.height > 2 * (m.marker + m.margin),
                "board too small for its markers; check size_cm, marker_cm and margin_cm",
            )
        return self


def _check(ok: bool, msg: str) -> None:
    """Raise a ValueError with `msg` when a condition is not met."""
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
    # For handheld paper, track motion immediately and disable fixed-camera and person checks.
    "paper": {
        "detect": {"method": "edges"},
        "track": {
            "fixed_camera": False,
            "monitor": False,
            "confirm": 2,
            "alpha_move": 0.8,
            "hold_frames": 15,
        },
        "occlusion": {"enabled": False, "ghost": False},
    },
    # Share the camera's colour enhancement with the headset by default.
    # A dark background remains available through --clean dark.
    "vr": {"detect": {"method": "edges"}, "occlusion": {"ghost": False}},
}


def merge(s: Settings, overrides: dict) -> Settings:
    """Apply nested overrides to the settings and reject unknown keys."""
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
    """Load a preset and apply the values of an optional settings file."""
    data: dict = {}
    if config:
        with open(config, "rb") as fh:
            data = tomllib.load(fh)
    preset = data.pop("preset", preset)
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {', '.join(PRESETS)}")
    s = merge(Settings(preset=preset), PRESETS[preset])
    return merge(s, data).validate()
