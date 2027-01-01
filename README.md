# Calypso

**Live whiteboard teleport.** A camera looks at a whiteboard from the side. Calypso finds the board
by itself, makes it flat, cleans the writing and hides the person in front of it. The result is shown
live in a browser and in a VR headset.

| Camera, from the side | What the viewer sees |
|---|---|
| ![A rendered room: a whiteboard seen from the side, with a person writing on it](docs/images/camera.jpg) | ![The same board, flat and clean, with the person see-through](docs/images/board.jpg) |

*A rendered test scene and the real output of the program.*

CO4204 Computer Vision mini project, University of Sri Jayewardenepura.

## What it does

- Finds the four corners automatically, from 0 to 60 degrees off-axis. Printed markers are optional.
- Straightens the board with a homography and estimates its true shape from the four corners.
- Removes uneven light and keeps the real handwriting and pen colours.
- Keeps the writing that a person covers. The person is hidden or drawn see-through.
- Shows the board on phones, laptops and a VR headset, through one web page.
- Saves the board before it is wiped, with rewind and PDF export.
- Runs at about 20 ms per 1080p frame on a laptop, without a graphics card.

## Install

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. uv installs Python and
all packages. A C++ compiler makes some steps faster, but it is optional.

```bash
git clone https://github.com/WWI2196/whiteboard-calypso.git
cd whiteboard-calypso
```

**macOS and Linux.** Install a compiler once: `xcode-select --install` on macOS,
`sudo apt install build-essential` on Ubuntu. Then:

```bash
uv run poe install           # packages and the C++ core; prints "core backend: c++"
uv run poe install-person    # recommended: person detection (downloads a small model)
```

**Windows 10 or 11.** Double-click `Start-Calypso.cmd`. It installs everything in a local folder the
first time, and then shows a menu. No compiler is needed. To use the commands below instead, install
[Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with
"Desktop development with C++".

**No compiler.** Set `UV_NO_GROUP=fast` first (`export UV_NO_GROUP=fast`, or `setx UV_NO_GROUP fast` on
Windows). The commands stay the same, and Calypso uses its Python versions of the C++ functions.

**pip instead of uv.** `pip install -r requirements-dev.txt`, or `requirements.txt` without a compiler,
or `requirements-person.txt` with person detection. Then run `calypso`.

## Run

| You want | Command |
|---|---|
| The live board on this computer | `uv run poe live --preset vr` |
| The board on phones and other computers | `uv run poe serve --preset vr` |
| The board in a VR headset | `uv run poe cert` once, then `uv run poe vr` |
| Another camera | add `--source 1`, or a part of its name: `--source realsense` |
| A video file instead of a camera | add `--source clip.mp4` |
| A test without a camera | `uv run poe runs-demo` (results in `logs/demo/`) |

1. Point the camera at the whiteboard. All four edges should be in the picture.
2. Start with nobody in front of the board. The outline turns solid when the board is found.
3. Press `q` in the camera window to stop.

On macOS, allow the camera for your terminal app the first time (System Settings > Privacy & Security >
Camera) and start again.

### In a VR headset

The computer with the camera does all the work. The headset only opens a web page.

1. On the camera computer run `uv run poe cert` once, then `uv run poe vr`. It prints an address.
2. Connect the headset's computer to the same network and open that address in Edge or Chrome. The browser
   warns about the home-made certificate. Continue only if the address is the one that was printed.
3. Press **VR**. The button appears when a headset is ready. No headset? Press **VR preview**.

Tested with an Oculus Rift S on a Windows PC. More ways to connect are in the [guide](docs/GUIDE.md#vr-headset).

> The web page has no password. Everybody on the same network can open it, so use a network you trust.

### Useful keys

`q` quit, `r` find the board again, `g` person see-through or hidden, `h` details, `l` lens calibration,
`s` save, `e` export a PDF. All keys and options are in the [guide](docs/GUIDE.md).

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

| Path | Content |
|---|---|
| `calypso/pipeline.py` | all steps for one camera frame |
| `calypso/detect/` | board search: `edges.py` (no markers) and `aruco.py` (printed markers) |
| `calypso/track.py`, `registration.py` | steady corners, camera and board movement, straightening |
| `calypso/geometry.py`, `calibrate.py`, `guided.py` | board shape, viewing angle, lens calibration |
| `calypso/enhance.py` | cleaning of the writing |
| `calypso/occlusion.py`, `person.py` | writing behind a person, person detection |
| `calypso/capture.py`, `cli.py`, `overlay.py` | cameras, the program itself, its windows |
| `calypso/serve.py`, `web/index.html` | web server, web page and VR room |
| `calypso/history.py`, `recorder.py` | saved boards, PDF, video recording |
| `core/` | C++17 kernels; `calypso/twins.py` holds the same functions in Python |
| `tests/`, `bench/`, `clips/` | tests, benchmarks with results, list of test clips |
| `docs/`, `references/` | user guide and calibration sheets; credits and licences |

## Tests and results

```bash
uv run poe check        # all tests, with the C++ core and in pure Python
uv run poe bench        # speed and hard scenes, writes bench/*.md
```

The tests draw rooms with a known board, so every corner error is measured against the exact answer.
Correct means less than 15 px.

| Rendered scenes | Correct |
|---|---|
| 40 random scenes, 0 to 60 degrees, markers and known board size | 40 of 40 |
| The same scenes, single frames without markers | 29 of 40 |
| A person walks in after the board was found, no markers | 39 of 40 |
| Busy rooms with doors, posters and windows, no markers | 58 of 60 |
| Low light and very low light, no markers | 30 of 30 each |
| Motion blur of 15 px and 30 px, no markers | 27 of 30 and 14 of 30 |

Details: [hard scenes](bench/stress.md), [speed](bench/speed.md), [time per step](bench/profile.md).

## Known limits

- If a person hides a side of the board at the start, the outline can be wrong. Press `r` when the board
  is clear, or drag the corner with the mouse.
- A white board on a white wall is hard to find in very bright or warm light. Printed markers help.
- Writing that was never visible cannot be shown. This also holds for writing under a strong reflection.
- Without lens calibration the viewing angle is an estimate.

## Credits

Calypso uses ideas and some adapted code from other projects, among them
[Whiteboard_scanner](https://github.com/clemuuuu/Whiteboard_scanner),
[Olympus_Whiteboard](https://github.com/Ryker32/Olympus_Whiteboard),
[tabula](https://github.com/diegosg-dev/tabula),
[lecture-pdf-maker](https://github.com/ishaanseth/lecture-pdf-maker),
[whiteboard-image-enhance](https://github.com/santhalakshminarayana/whiteboard-image-enhance) and
[webxr-samples](https://github.com/immersive-web/webxr-samples). Person detection uses Google's pretrained
[MediaPipe](https://ai.google.dev/edge/mediapipe) model; nothing was trained here.
[`references/CREDITS.md`](references/CREDITS.md) lists every source, what was used, and its licence.
