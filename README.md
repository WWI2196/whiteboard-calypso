# Calypso

Calypso turns an angled camera view of a whiteboard into a flat, readable view
for a desktop window, a browser or a VR headset. It finds the board corners
automatically, corrects perspective and uneven lighting, and remembers the
last clear view of writing when a presenter blocks the camera.

| Camera view | Corrected board |
|---|---|
| ![Synthetic camera view of a presenter at an angled whiteboard](docs/images/camera.jpg) | ![Calypso output showing the straightened board and a translucent presenter](docs/images/board.jpg) |

*A synthetic test scene and the corresponding Calypso output.*

CO4204 Computer Vision mini project, University of Sri Jayewardenepura.

## Features

- Detects an unmarked board by its edges. Optional printed ArUco markers help
  when the board blends into its background.
- Corrects perspective with a homography and preserves handwriting and pen colour.
- Keeps previously visible writing behind a presenter, with an optional
  translucent outline.
- Shares the live board with a browser or WebXR headset. The viewer supports
  zoom, an enlarged reading strip and a desktop VR preview.
- Saves board states for rewind and PDF export, including snapshots before erasures.

## Quick start

Clone the repository with Git.

```bash
git clone https://github.com/WWI2196/whiteboard-calypso.git
cd whiteboard-calypso
```

### macOS and Linux

Install uv. For the optional C++ backend, install a compiler with
`xcode-select --install` on macOS or `sudo apt install build-essential` on Ubuntu.
[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv run poe install
uv run poe live --preset vr
```

On macOS, grant camera access to the app running your terminal in
**System Settings → Privacy & Security → Camera**, then restart Calypso.

### Windows 10 or 11

Open `Start-Calypso.cmd` and choose **1** for the live camera. If the launcher
installs uv on the first run, close and reopen it when prompted. The launcher
uses Python 3.12 and works without a compiler. For the C++ backend, install the
**Desktop development with C++** workload and use the uv commands above.
[Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)

### Other installation options

- **Pure Python with uv.** Set `export UV_NO_GROUP=fast` in a macOS or Linux shell,
  or `$env:UV_NO_GROUP = "fast"` in PowerShell, before running the uv commands.
  `uv run calypso info` reports the active backend.
- **pip.** From a virtual environment, run `python -m pip install -r requirements.txt`,
  then run `calypso`. Use `requirements-person.txt` to include MediaPipe, or
  `requirements-dev.txt` for development tools and the C++ backend. Run
  `calypso models` to download the model after installing the person requirements.
- **Optional person detection with uv.** Run `uv run poe install-person` to install
  MediaPipe and download the pretrained model. Calypso can also use motion alone
  to protect covered writing.

## Use the live board

1. Point the camera at the board with a little space around all four edges.
2. Start with the board clear. The outline becomes solid when tracking locks on.
3. Press `q` or Esc in the camera window to quit.

| Task | Command or option |
|---|---|
| View the board on the camera computer | `uv run poe live --preset vr` |
| Open the viewer on another device | `uv run poe serve --preset vr`, then open the printed address from the same network |
| Select a different camera | Add `--source 1` or part of its name, such as `--source realsense` |
| Play a recording | Add `--source clip.mp4` |
| Use a measured board | Add its width and height in centimetres, such as `--board 180x120` |
| Try sample scenes without a camera | `uv run poe runs-demo` writes the report to `logs/demo/runs.md` |

Press `r` to find the board again, `g` to toggle the presenter outline,
`l` for lens calibration or `h` for the camera display details. Use `k` to save
the clean board, `s` to save camera and board images, and `e` to export the
saved boards as a PDF. [All desktop controls](docs/GUIDE.md#keys)

### In a VR headset

1. On the camera computer, run `uv run poe cert` once and then `uv run poe vr`.
2. Open the printed HTTPS address in the browser that runs the headset. Over
   the network, the browser must trust the certificate.
3. Choose **VR** when the headset is ready. Choose **VR preview** to explore
   the same view on a regular screen.

The camera computer processes the video. The web viewer has no login, so
share it only on a network you trust. [Headset setup and local connection options](docs/GUIDE.md#vr-headset)

## How it works

```mermaid
flowchart LR
    CAM["Camera<br/>newest frame only"] --> MON["Camera check<br/>covered or moved?"]
    MON --> FIND["Find the board<br/>edges or markers"]
    FIND --> TRACK["Track<br/>smooth and hold corners"]
    TRACK --> WARP["Straighten<br/>homography"]
    WARP --> CLEAN["Clean<br/>light, noise, ink"]
    CLEAN --> KEEP["Keep covered writing<br/>person removal"]
    KEEP --> OUT["Browser and VR"]
```

| Path | Role |
|---|---|
| [`calypso/pipeline.py`](calypso/pipeline.py) | Runs the processing stages for each frame and reports status and timings |
| [`calypso/detect/`](calypso/detect/) | Finds corners using edges or printed ArUco markers |
| [`track.py`](calypso/track.py), [`registration.py`](calypso/registration.py), [`geometry.py`](calypso/geometry.py) | Tracks corners and camera movement, estimates the board shape and rectifies the image |
| [`calibrate.py`](calypso/calibrate.py), [`guided.py`](calypso/guided.py) | Measures lens distortion and guides the camera setup |
| [`enhance.py`](calypso/enhance.py), [`occlusion.py`](calypso/occlusion.py), [`person.py`](calypso/person.py) | Cleans writing, preserves covered areas and optionally detects the presenter |
| [`calypso/cli.py`](calypso/cli.py), [`calypso/serve.py`](calypso/serve.py), [`calypso/web/`](calypso/web/) | Desktop controls, web server and browser viewer |
| [`history.py`](calypso/history.py), [`recorder.py`](calypso/recorder.py) | Board snapshots, PDF export and video recording |
| [`core/`](core/), [`calypso/twins.py`](calypso/twins.py) | C++17 kernels and their pure-Python equivalents |
| [`tests/`](tests/), [`bench/`](bench/), [`clips/`](clips/) | Tests, benchmark reports and recorded test clip definitions |

## Tests and results

```bash
uv run poe check
uv run poe bench
```

`check` runs the test suite with the installed backend and again in pure Python.
`bench` regenerates the performance and detection reports under `bench/`.
The results below use synthetic scenes with known corners. A detection counts
as correct when the largest corner error is under 15 pixels.

| Rendered scenes | Correct |
|---|---|
| 40 random scenes, 0 to 60 degrees, markers and known board size | 40 of 40 |
| The same scenes, single frames without markers | 29 of 40 |
| A person walks in after the board was found, no markers | 39 of 40 |
| Busy rooms with doors, posters and windows, no markers | 58 of 60 |
| Low light and very low light, no markers | 30 of 30 each |
| Motion blur of 15 px and 30 px, no markers | 27 of 30 and 14 of 30 |

The recorded 1080p benchmark on Apple Silicon took 18.6 ms per frame with
the C++ backend in one marker-free scene with a walking presenter.
[Detection report](bench/stress.md) · [Speed report](bench/speed.md) · [Stage timings](bench/profile.md)

## Known limits

- A covered edge can prevent a reliable initial lock. Press `r` when the view
  clears, or use the mouse to adjust the corners.
- Similar board and wall colours can make the edges hard to detect. Printed
  markers help, especially in bright or uneven lighting.
- Writing needs at least one clear camera view. A saturated reflection, a cover
  or too few camera pixels can prevent recovery.
- Lens calibration improves the viewing angle estimate.

See the [user guide](docs/GUIDE.md) for calibration, marker placement, presets,
Docker and troubleshooting.

## Credits

Calypso uses ideas and some adapted code from other projects, among them
[Whiteboard_scanner](https://github.com/clemuuuu/Whiteboard_scanner),
[Olympus_Whiteboard](https://github.com/Ryker32/Olympus_Whiteboard),
[tabula](https://github.com/diegosg-dev/tabula),
[lecture-pdf-maker](https://github.com/ishaanseth/lecture-pdf-maker),
[whiteboard-image-enhance](https://github.com/santhalakshminarayana/whiteboard-image-enhance) and
[webxr-samples](https://github.com/immersive-web/webxr-samples). Optional person
detection uses a pretrained [MediaPipe](https://ai.google.dev/edge/mediapipe) model.
[Full source credits and licence notices](references/CREDITS.md)
