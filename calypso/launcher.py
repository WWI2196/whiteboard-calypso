"""Start menu opened by Start-Calypso.cmd on Windows."""

import sys

from .cli import main as run
from .person import download_model


def main(args):
    """Show the start menu and run the selected command."""
    if args:
        return run(args)
    print("Calypso   /   Whiteboard\n")
    print(
        "1   Live camera\n"
        "2   Calibration demo without a camera\n"
        "3   Local VR viewer\n"
        "4   Check installation"
    )
    mode = input("\nChoose 1-4 [1] ").strip() or "1"
    if mode == "2":
        return run(["calibration-demo"])
    if mode == "4":
        return run(["info"])
    if mode not in ("1", "3"):
        print("Choose a number from 1 to 4.")
        return 2
    # Fetch the optional model before capture starts to avoid a download during use.
    try:
        download_model()
    except OSError as exc:
        print(f"No person model ({exc}). New writing will appear later.")
    import cv2

    try:
        for camera in cv2.videoio_registry.enumerateDevices(cv2.CAP_MSMF):
            print(f"{camera.cam_idx}   {camera.cam_name}")
    except (AttributeError, cv2.error):
        pass
    source = input("Camera number [0] ").strip() or "0"
    if not source.isdecimal():
        print("Enter a camera number.")
        return 2
    opts = ["run", "--preset", "vr", "--source", source]
    if mode == "3":
        opts.extend(["--serve", "--host", "127.0.0.1"])
    return run(opts)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
