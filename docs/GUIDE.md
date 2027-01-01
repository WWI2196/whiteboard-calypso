# User guide

[Install and first start](../README.md) · [Camera](#camera) · [VR headset](#vr-headset) ·
[Web page](#web-page) · [Lens calibration](#lens-calibration) · [Printed markers](#printed-markers) ·
[Keys](#keys) · [Settings](#settings) · [Test clips](#test-clips) · [Problems](#problems)

`uv run poe` lists every task. Extra words go to the program, for example
`uv run poe live --preset vr --source 1 --width 1920 --height 1080`.

## Camera

- Put the camera on something that stands still. All four edges of the board should be visible, with a
  little space around them.
- For 35 degrees at a distance of 2 m, move the camera 1.4 m to the side of the board's centre.
- Choose the camera with `--source`: a number, a part of its name (`macbook`, `realsense`), a video file, a
  photo or a stream address. Numbers change when a camera is plugged in, names do not.
  `uv run calypso info` lists the connected cameras.
- An Intel RealSense works as a normal colour camera. On Windows choose the entry that ends in **RGB**.
- If you know the size of the writing area, add it in centimetres: `--board 180x120`.

| Preset | For |
|---|---|
| `classroom` | the default: printed markers if there are any, otherwise edges |
| `vr` | no markers, person hidden, for the headset |
| `no-markers` | edges only |
| `far` | camera at the back of the room |
| `glare` | strong lamps or windows reflected on the board |
| `paper` | a sheet of paper held in the hand |

## VR headset

The headset opens the web page of Calypso. Browsers allow VR only on a secure page: `https`, or
`http://localhost`.

**Headset on a PC (for example Oculus Rift S), camera on another computer**

1. Camera computer: `uv run poe cert` once, then `uv run poe vr`.
2. PC: start the headset's own program first. Open the printed `https://` address in Edge or Chrome and
   accept the certificate if the address is the right one.
3. Press **VR**.

**Camera and headset on the same Windows PC.** Start `Start-Calypso.cmd`, choose 3 and open
`http://localhost:8000`. No certificate is needed.

**Meta Quest over USB** (not tested). Allow USB debugging in the headset and install the Android Platform
Tools. Then:

```bash
adb reverse tcp:8000 tcp:8000
```

```bash
uv run poe vr-usb
```

Open `http://localhost:8000` in the headset. Afterwards run `adb reverse --remove tcp:8000`.

**In the room.** The board stands 1.5 m in front of you. Aim at it and pull the trigger to zoom, and pull
again to zoom out. Aim beside the board to change its distance. The bar under the board goes to earlier boards
and changes the background. The grip returns to the live board.

**Without a headset** press **VR preview** on the web page. It draws the same room. Drag to look around.
**Record** films it.

## Web page

`uv run poe serve --preset vr` prints an address and a QR code for devices on the same network.

- Scroll or pinch to zoom, drag to move, double-click to fit.
- **Camera** shows size, focus, light, viewing angle and delay.
- **History** shows the saved boards and downloads them as a PDF.
- **Read** enlarges one line of writing.
- The look menu (Natural, Vivid, Warm, Dark) changes only your own view.
- On the camera computer itself, `localhost:8000` also has a menu to change the camera, and
  VR recordings can include the camera picture. Other devices receive only the board.
- A slow connection gets smaller pictures by itself, so the view stays live.
- `/stream.mjpg` gives the board to other programs, for example VLC or OBS.

| Key | Action |
|---|---|
| `+` `-` `0` | zoom in, zoom out, fit the board |
| `d` | open the reading strip; `,` and `.` change the line, the arrow keys move the area |
| `[` and `]` | earlier and later saved boards |
| `h` | details |
| `k` | next look |
| `v` | VR preview; there, `n` changes the room and `r` records a video |
| Esc | close |

There is no login. Use a network you trust.

## Lens calibration

Calibration is optional. It corrects a wide lens and makes the viewing angle exact.

1. Print [Calypso-A4.pdf](Calypso-A4.pdf) at 100% on A4 and fix it to something flat. One square is 30 mm.
2. Press `l` in the camera window, then Enter.
3. Hold the sheet as shown on the screen and press Enter for each of the
   [15 positions](Calypso-15-poses.pdf). `u` goes one step back.
4. After the last position, press `f` to calculate the result. An error of up to 1 pixel is good and is
   saved automatically. With a larger error, press Enter to add more views, or `y` to save it anyway.

The first screen also manages saved calibrations: Tab selects one, `r` uses it, `x` turns the correction
off, `a` turns automatic loading at the start on or off, and `d` opens a practice run.

The result is stored for this camera and picture size, and is loaded by itself the next time. Calibrate again after
changing the zoom or the picture size. To practise without a camera, run `uv run calypso calibration-demo`.

A calibration in a file works too: `uv run poe calibrate` writes `camera.json`, and
`uv run poe live --calibration camera.json` uses it.

## Printed markers

Markers help on a white wall, or when people hide the sides of the board.

1. `uv run poe sheets` writes `calypso_markers.png`. Print it at 100% and cut the four markers out.
2. Put them near the corners: 0 top left, 1 top right, 2 bottom right, 3 bottom left.
3. Measure the board, the markers and their distance from the edge, in centimetres:

```bash
uv run poe live --board 180x120 --marker 6 --margin 2
```

With these sizes, two visible markers are enough.

## Keys

| Key | Action |
|---|---|
| `q`, Esc | stop |
| space | pause |
| `r` | find the board again |
| mouse | drag a corner by hand; `a` returns to automatic |
| `g` | person see-through or hidden |
| `p` | person removal on or off |
| `c` | next cleaning style; `natural` is the default |
| `m` | search with markers, edges or both |
| `f` | far mode |
| `b` | compare the camera picture with the clean board |
| `d` | enlarge one line of writing; `,` and `.` change the line, `-` and `+` the zoom |
| `h` | details and keys |
| `l` | lens calibration |
| `v` | record the camera and the clean board as a video, in the Movies or Videos folder |
| `k` | save the clean board |
| `s` | save the camera picture and the clean board in `captures/` |
| `[` and `]` | earlier and later saved boards |
| `e` | save all boards as a PDF in `captures/` |

## Settings

Settings can be kept in a file and used with `--config calypso.toml`. Flags on the command line win.
All settings and their defaults are in [`calypso/settings.py`](../calypso/settings.py).

```toml
preset = "classroom"

[board]
size_cm = "180x120"
marker_cm = 6
margin_cm = 2

[clean]
preset = "dark"
```

A PDF from a recorded lecture:

```bash
uv run poe export --source lecture.mp4 --pdf lecture.pdf
```

## Test clips

`clips/clips.toml` lists clips and their conditions. The videos are not in the repository. For each clip:

1. `uv run poe record 01_baseline.mp4` records 40 seconds.
2. `uv run poe mark 01_baseline.mp4` opens it. Click the four true corners and press Enter.
3. `uv run poe runs` tests all clips and writes `bench/runs.md`.

`uv run poe runs-demo` does the same with three drawn clips.

## Problems

| Problem | What to do |
|---|---|
| Black camera picture on macOS | Allow the camera for your terminal app in Privacy & Security, then start again. |
| Wrong camera | Use its name: `--source macbook`. |
| "Address already in use" | Calypso is still running in another window. Stop it, or add `--port 8001`. |
| Another device cannot open the page | Both must be on the same network, and the firewall must allow Python. Some public networks block it; use a phone hotspot. |
| No **VR** button | The page must be `https` or `localhost`, and the headset's program must be running. |
| New writing appears late | Install person detection: `uv run poe install-person`. |
| A DLL is missing on Windows | `winget install --id Microsoft.VCRedist.2015+.x64 -e` |
| The outline is wrong | Press `r` when nobody hides the board, or drag the corners. |
