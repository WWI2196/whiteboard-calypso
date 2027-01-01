"""Camera identification that does not depend on the changeable camera number."""

import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class Device:
    """A camera name and a key that stays the same after the camera is reconnected."""

    name: str
    key: str | None = None


# Match OpenCV's orderedVideoCaptureDevices in cap_avfoundation_mac.mm.
# Enumerate camera devices through the system Objective-C bridge.
_MAC_LIST = """
ObjC.import("AVFoundation");
const cam = $.NSClassFromString("AVCaptureDevice");
const devices = ObjC.unwrap(cam.devicesWithMediaType("vide"))
    .concat(ObjC.unwrap(cam.devicesWithMediaType("muxx")));
JSON.stringify(devices.sort((a,b) => Number(a.uniqueID.compare(b.uniqueID)))
    .map(d => [ObjC.unwrap(d.localizedName), ObjC.unwrap(d.uniqueID)]))
"""


def _mac_devices():
    """Return the name and unique ID of each camera in OpenCV's order."""
    return json.loads(
        subprocess.check_output(
            ["/usr/bin/osascript", "-l", "JavaScript", "-e", _MAC_LIST],
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
    )


def cameras() -> list[tuple[int, str]]:
    """Return the number and name of every connected camera.

    The numbers can change when a camera is connected or removed.
    """
    try:
        if platform.system() == "Darwin":
            return [(i, name) for i, (name, _) in enumerate(_mac_devices())]
        api = cv2.CAP_MSMF if platform.system() == "Windows" else cv2.CAP_V4L2
        return [(d.cam_idx, d.cam_name) for d in cv2.videoio_registry.enumerateDevices(api)]
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError, cv2.error):
        return []


def find_camera(name: str) -> int | None:
    """Return the number of the camera whose name contains `name`.

    A RealSense camera appears more than once. Its colour sensor is preferred.
    """
    found = [
        (not full.endswith("RGB"), i) for i, full in cameras() if name.casefold() in full.casefold()
    ]
    return min(found)[1] if found else None


def windows_device(index, backend):
    """Return the camera entry from the Windows backend that opens the camera."""
    fallback = Device(f"Camera {index}")
    if backend not in ("MSMF", "DSHOW"):
        return fallback
    try:
        from cv2_enumerate_cameras import enumerate_cameras

        api = getattr(cv2, "CAP_" + backend)
        devices = enumerate_cameras(api)
        match = next((c for c in devices if c.index == index and c.backend == api), None)
        if not match or not match.path:
            return fallback
        path = match.path.casefold()
        if sum((c.path or "").casefold() == path for c in devices) != 1:
            return fallback
        enum = getattr(cv2.videoio_registry, "enumerateDevices", None)
        if enum and {d.cam_idx: d.cam_name for d in enum(api)}.get(index) != match.name:
            return fallback
        identity = f"windows/{backend}/{path}"
        return Device(match.name or fallback.name, hashlib.sha256(identity.encode()).hexdigest())
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError, cv2.error):
        return fallback


def identify(spec, backend="MSMF"):
    """Return the identity of a camera, without a key when the identity cannot be verified.

    Stream addresses are never included because they can contain credentials.
    """
    if not isinstance(spec, int):
        return Device("Stream")
    fallback = Device(f"Camera {spec}")
    try:
        if platform.system() == "Windows":
            return windows_device(spec, backend)
        if platform.system() == "Darwin":
            devices = _mac_devices()
            name, uid = devices[spec]
            if not uid or not name or sum(row[1] == uid for row in devices) != 1:
                return fallback
            enumerate_devices = getattr(cv2.videoio_registry, "enumerateDevices", None)
            if enumerate_devices:
                actual = {d.cam_idx: d.cam_name for d in enumerate_devices(cv2.CAP_AVFOUNDATION)}
                if actual.get(spec) != name:
                    return fallback
            identity = "avfoundation/" + uid
        elif platform.system() == "Linux":
            node = Path(f"/dev/video{spec}")
            links = sorted(p for p in Path("/dev/v4l/by-id").glob("*") if p.resolve() == node)
            if not links:
                return fallback
            name = (Path("/sys/class/video4linux") / node.name / "name").read_text().strip()
            identity = "v4l/" + links[0].name
        else:
            return fallback
        return Device(name, hashlib.sha256(identity.encode()).hexdigest())
    except (OSError, ValueError, IndexError, TypeError, subprocess.SubprocessError, cv2.error):
        return fallback
