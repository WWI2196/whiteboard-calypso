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

### Libraries and versions

Calypso needs Python 3.11 or newer. It was developed with Python 3.14, and the tests also run on
Python 3.12. These are the versions installed by uv. The full list is in
[`requirements.txt`](requirements.txt), [`requirements-person.txt`](requirements-person.txt) and
[`requirements-dev.txt`](requirements-dev.txt).

| Library | Version | Used for |
|---|---|---|
| OpenCV (`opencv-contrib-python`) | 5.1.0.95 | Image processing, camera input and windows |
| NumPy | 2.5.5 (2.4.6 on Python 3.11) | Calculations on images |
| MediaPipe | 1.2.3 | Optional person detection |
| cv2-enumerate-cameras | 1.4.0 | Camera names on Windows |
| nanobind, scikit-build-core | 2.4 and 0.10, or newer | Building the optional C++17 backend |
| pytest, Poe the Poet | 9.2.0, 0.49.0 | Tests and the `poe` commands |
| Ruff, clang-format | 0.17.8, 23.1.8 | Code style |

## Use the live board

1. Point the camera at the board with a little space around all four edges.
2. Start with the board clear. The outline becomes solid when tracking locks on.
3. Press `q` or Esc in the camera window to quit.

| Task | Command or option |
|---|---|
| View the board on the camera computer | `uv run poe live --preset vr` |
| Open the viewer on another device | `uv run poe serve --preset vr`, then open the printed address from the same network |
| Use another camera | See [Choose the camera](#choose-the-camera) |
| Play a recording | Add `--source clip.mp4` |
| Use a measured board | Add its width and height in centimetres, such as `--board 180x120` |
| Try sample scenes without a camera | `uv run poe runs-demo` writes the report to `logs/demo/runs.md` |

### Choose the camera

`uv run calypso info` lists the connected cameras with their numbers and names.
Without `--source`, Calypso uses camera 0.

| Camera | Command |
|---|---|
| Built-in laptop camera | `uv run poe live --preset vr --source macbook`, or `--source 0` |
| External USB camera | `uv run poe live --preset vr --source 1`, or part of its name |
| Intel RealSense (colour picture) | `uv run poe live --preset vr --source realsense` |
| Phone or network camera | `uv run poe live --preset vr --source http://ADDRESS`, with the address shown by the camera app |

The same option works with `poe serve` and `poe vr`. A name is safer than a number, because
numbers can change when a camera is plugged in.

To change the camera while Calypso is running, start it with `poe serve`, open
`http://localhost:8000` on the camera computer and pick one from the camera menu. The menu
appears when more than one camera is connected. On Windows, `Start-Calypso.cmd` lists the
cameras and asks for a number.

### Calibrate the lens

Calibration is optional. It removes lens distortion and makes the viewing angle accurate.

1. Print [Calypso-A4.pdf](docs/Calypso-A4.pdf) at 100% and fix it to something flat.
2. Press `l` in the camera window, then Enter.
3. Copy each position shown on the screen and press Enter to capture it. Press `f` after
   the last one.

The result is saved for that camera and picture size. Calibrate each camera once.
[All calibration steps](docs/GUIDE.md#lens-calibration)

### Keyboard shortcuts in the camera window

Click the camera or the board window first, then press a key.

| Key | Action | Use it when |
|---|---|---|
| `h` | Show or hide the details panel | The board size in pixels, viewing angle, focus, light or stage timings are needed |
| `g` | Show the presenter as a translucent figure, or hide them | The audience should see where the presenter is pointing |
| `l` | Open lens calibration | A new or wide-angle camera is used for the first time |
| `b` | Compare with the uncleaned camera picture | The effect of the cleaning should be checked |
| `d` | Enlarge one line of writing. `,` `.` change the line, `-` `+` the zoom | The writing is too small to read |
| `r` | Find the board again | The outline is wrong, or the camera or board was moved |
| Mouse, `a` | Drag a corner by hand. `a` returns to automatic corners | The edges cannot be found automatically |
| `m` | Change the detector: automatic, markers or edges | Printed markers are used, or should be ignored |
| `f` | Turn far mode on or off | The board is small in the camera picture |
| `c` | Change the cleaning style | The default natural look does not suit the board |
| `p` | Turn person removal on or off | Nobody stands in front, or the raw view is wanted |
| Space | Pause or resume | A moment should stay on the screen |
| `[` `]` | Show an earlier or later saved board | Erased writing is needed again |
| `k` | Save the clean board as an image | Only the writing is needed |
| `s` | Save the camera picture and the board | Both views are needed for a report |
| `v` | Start or stop a video of both views | A lecture or test should be recorded |
| `e` | Export the saved boards as a PDF | The lecture notes should be shared |
| `q`, Esc | Quit | |

| `h`: details panel | `l`: lens calibration |
|---|---|
| ![Camera window with the details panel open](docs/images/key-h-details.jpg) | ![Lens calibration screen](docs/images/key-l-calibration.jpg) |
| **`g`: translucent presenter** | **`b`: comparison with the camera picture** |
| ![Board with a translucent presenter in front of the writing](docs/images/key-g-translucent.jpg) | ![Straightened camera picture before cleaning](docs/images/key-b-compare.jpg) |

### The two web views

`uv run poe serve --preset vr` starts a web page with the live board. The same page
offers different controls on the camera computer and on other devices.

| | Local view | Streamed view |
|---|---|---|
| Opened on | The camera computer | A phone, laptop or headset computer on the same network |
| Address | `http://localhost:8000` | The address or QR code printed in the terminal |
| Purpose | Set up and control the camera | Watch the board |
| Change the camera | Yes, when more than one is connected | No |
| Camera picture in VR recordings | Yes | No, only the board is sent |
| Zoom, reading strip, history, details, VR preview | Yes | Yes |

**Local view**, with the camera menu and the details panel (`H`):

![Local web view with the camera menu and details panel](docs/images/web-local.jpg)

**Streamed view**, as seen on another device:

![Streamed web view on another computer](docs/images/web-stream.jpg)

**VR preview** (`V`), which shows the headset room on a normal screen:

![VR preview with the board in the dusk room](docs/images/web-vr-preview.jpg)

On a phone, the **Read** button enlarges one line at a time.
[Phone view](docs/images/web-phone.jpg) · [Keys of the web page](docs/GUIDE.md#web-page)

*All pictures show a synthetic scene processed by the running application.*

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

`check` verifies the code style and runs the test suite with the installed backend
and again in pure Python. `uv run poe format` formats the Python and C++ sources.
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

### Ten runs with real recordings

The runs differ in the object, the person, the light and the starting position. The board counts as
found when the largest corner error at the end is at most 5% of the board's diagonal, in both of two
repetitions. The error column shows the larger one.

| Run | Condition | Error | Board found | Writing legible |
|---|---|---|---|---|
| 1 | Whiteboard 1, a person covers the right edge at the start | 29.7% | No | No |
| 2 | Whiteboard 1, the writer walks past at the start | 1.4% | Yes | Yes |
| 3 | Whiteboard 1, the writer works near the left edge at the start | 33.2% | No | No |
| 4 | Whiteboard 1, the writer works in the middle at the start | 1.8% | Yes | Yes |
| 5 | Whiteboard 2, full of writing, a person beside it | 1.2% | Yes | Yes |
| 6 | Whiteboard 2, pushed by the writer during the run | 2.9% | Yes | Yes |
| 7 | Sheet of A4 paper, warm room light | 3.0% | Yes | No |
| 8 | Sheet of A4 paper, camera moved at the start | 5.2% | No | No |
| 9 | Sheet of A4 paper, dim light | 2.7% | Yes | No |
| 10 | Sheet of A4 paper, light of a lamp | 1.4% | Yes | No |

The board was found in 7 of 10 runs, and the writing was also legible in 4. Thin pen on the sheets
was only about 10 pixels high in the camera picture, which is too small to read. Most of these
recordings had also been used during development.

The recorded 1080p benchmark on Apple Silicon took 18.6 ms per frame with
the C++ backend in one marker-free scene with a walking presenter.
[Detection report](bench/stress.md) · [Speed report](bench/speed.md) · [Stage timings](bench/profile.md)

## Known limits

- A person near an edge of the board at the start can lead to a wrong outline. Press `r`
  when the view clears, or use the mouse to adjust the corners.
- Similar board and wall colours can make the edges hard to detect. Printed
  markers help, especially in bright or uneven lighting.
- Writing needs at least one clear camera view. A saturated reflection, a cover
  or too few camera pixels can prevent recovery.
- Lens calibration improves the viewing angle estimate.

See the [user guide](docs/GUIDE.md) for calibration, marker placement, presets
and troubleshooting.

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
