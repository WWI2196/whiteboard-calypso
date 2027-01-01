# Credits and reference projects

Calypso was built after studying the projects below. This file says what each one gave us,
under which licence, and where it lives in our code. Every source is listed, including ideas that
were rewritten from scratch.

The folders here hold the licence texts of the projects whose code was adapted. The projects themselves
are not part of this repository.

## What Calypso uses, and from where

| Source | Licence | What we took | Where in Calypso |
|---|---|---|---|
| [clemuuuu/Whiteboard_scanner](https://github.com/clemuuuu/Whiteboard_scanner) (794fe4e) | MIT, (c) 2026 clemuuuu | **Code adapted:** StableBoard (keep the board, copy only cells that stayed still, block changed blobs that touch motion), CameraMonitor (black frame and phase-correlation bump check), the threaded `Stream` capture. **Ideas:** lighting division, white snap. | `occlusion.py`, `track.py` (CameraMonitor), `capture.py`, `enhance.py` |
| [Ryker32/Olympus_Whiteboard](https://github.com/Ryker32/Olympus_Whiteboard) (1321ca8) | none stated (see below) | **Ideas, rewritten:** ink/white unmixing that keeps marker colours, ink alpha from darkness and colourfulness, lighting estimate with people excluded, edge-finder checks (brightness step across each side, reject quads hugging the border, Otsu blob fallback), chroma (max minus min channel), which our whiteness fallback subtracts from grey to find a white board on a beige wall. | `enhance.py`, `core/src/kernels.cpp` (ink_alpha, compose), `detect/edges.py` |
| [diegosg-dev/tabula](https://github.com/diegosg-dev/tabula) (1e95697) | MIT, (c) 2026 Diego | **Ideas, rewritten:** glare mask (brighter than the smooth lighting means reflection), hysteresis gating with thresholds from the noise level. MJPEG endpoint (`/api/stream`) as the idea for our `/stream.mjpg`. | `enhance.py`, `core/src/kernels.cpp` (hysteresis), `serve.py` |
| [immersive-web/webxr-samples](https://github.com/immersive-web/webxr-samples) (6d54846) | MIT | **Code adapted:** the immersive-vr session flow of `vr-barebones.html` (support check, request session, XRWebGLLayer, local reference space, per-view viewport loop). The textured board quad is ours. | `calypso/web/index.html` |
| [PicoPlanetDev/whiteboard-recorder](https://github.com/PicoPlanetDev/whiteboard-recorder) (8cc3c98) | none stated (see below) | **Idea:** four ArUco markers at the board corners. Fitting the board to any 2+ visible markers with a board model is ours. | `detect/aruco.py` |
| [ishaanseth/lecture-pdf-maker](https://github.com/ishaanseth/lecture-pdf-maker) (d123374) | MIT, (c) 2026 Ishaan Seth | **Idea and API usage:** MediaPipe Tasks ImageSegmenter with the selfie multiclass model to mask the lecturer. **Adapted:** the page-cut rule (ink of an earlier state with no ink near it now = lost; cut when enough is lost) made online for pre-erase snapshots; the one-PDF-page-per-board-state idea (we write the PDF ourselves, no img2pdf). | `person.py`, `history.py` |
| [andrewdcampbell/OpenCV-Document-Scanner](https://github.com/andrewdcampbell/OpenCV-Document-Scanner) (d3683eb) | none stated | Background: the classic contour-to-quad approach our edge finder improves on (we intersect fitted sides instead of taking hull corners). **Adapted:** corner dragging from `polygon_interacter.py` (grab the nearest corner within a radius, drag, release), rewritten for OpenCV windows. | `detect/edges.py`, `scanbox.py` |
| [santhalakshminarayana/whiteboard-image-enhance](https://github.com/santhalakshminarayana/whiteboard-image-enhance) (508ff2d) | MIT | **Adapted:** the percentile contrast stretch (`contrast_stretch`), pinned to the board's white level, in the `faint` cleaning style. Also a comparison baseline. | `enhance.py` (enhance_faint) |
| [opencv/opencv samples](https://github.com/opencv/opencv/tree/4.x/samples) (4.x branch) | Apache-2.0 | **Flow adapted:** `calibrate_camera_charuco.cpp` (detect the ChArUco board, `matchImagePoints`, collect views, `calibrateCamera`). Choosing distinct views, the sheet, undistortion and the DLT are ours. | `calibrate.py` |
| [DocsaidLab/DocAligner](https://github.com/DocsaidLab/DocAligner) (3275b0f) | Apache-2.0 | **Not used yet.** Candidate pretrained corner model to compare against our detector. | none |
| [cabanier/WebXRLayers-samples](https://github.com/cabanier/WebXRLayers-samples) (e857837) | MIT | **Not used yet.** `quad.html`: WebXR quad layer, for sharper board text in the headset. | none |
| [google-ai-edge/mediapipe-samples](https://github.com/google-ai-edge/mediapipe-samples) (e7ea8f9, `examples/hand_landmarker/python` only) | Apache-2.0 | **Not used yet.** Hand Landmarker example, for a finger-pointer dot on the board. | none |
| [wjakob/nanobind_example](https://github.com/wjakob/nanobind_example) (03bd872) | BSD-3-Clause | **Not used yet.** cibuildwheel workflow for ready-made wheels of the C++ core. | none |
| [bhargavaurala/accessmath-icfhr2018](https://github.com/bhargavaurala/accessmath-icfhr2018) (b027843) | GPL-3.0 | **Ideas only, not used.** Lecture whiteboard summarisation; erase detection from the total ink count over time. Our per-region lost-ink rule is different. | none |

Also considered (read, not cloned): [RapidAI/RapidOCR](https://github.com/RapidAI/RapidOCR)
(Apache-2.0, ONNX OCR, for a legibility score) and OpenCV `dnn_superres` with the ESPCN /
FSRCNN models ([fannymonori/TF-ESPCN](https://github.com/fannymonori/TF-ESPCN),
[Saafke/FSRCNN_Tensorflow](https://github.com/Saafke/FSRCNN_Tensorflow), Apache-2.0).

### Marker-free tracking and scan mode

| Reference | Comparison and use |
|---|---|
| [OpenCV plane tracker](https://github.com/opencv/opencv/blob/4.x/samples/python/plane_tracker.py), 4.x, Apache-2.0 | Uses ORB features to identify a textured plane. Calypso already has corners. We compare a 144 px square image of the writing at four rotations in `registration.py`. Original implementation, no source copied. |
| [OpenCV LK tracking](https://github.com/opencv/opencv/blob/4.x/samples/python/lk_track.py), 4.x, Apache-2.0 | Forward and reverse flow check short movements. The sample inspired the forward and reverse check in `SensorStack` in `enhance.py`. The original implementation here estimates only a small translation between bursts using separated features. It rejects large motion. No code copied. |
| [Noteshrink](https://github.com/mzucker/noteshrink), MIT | Background study of colour and brightness for separating writing from paper. No palette quantisation or external code used. |
| Olympus Whiteboard, listed above | Its channel spread and unmixing ideas informed `_scan_colour`. Calypso combines local noise and nearby stroke depth to reject fringes. No additional third-party code copied. |
| [OpenCV JPEG parameters](https://github.com/opencv/opencv/blob/4.x/modules/imgcodecs/include/opencv2/imgcodecs.hpp), Apache-2.0 | The JPEG encoder is configured for full chroma resolution in `history.board_jpeg` for streaming and archives. |
| OpenCV-Document-Scanner, d3683eb, listed above | Its sharpening step informed the use of Gaussian unsharp masking. Our scan mode keeps colour and uses the existing noise-based ink gate in `enhance.py`. No new third-party code. |

Background reading for the distant-sheet comparison included [Handheld Multi-Frame Super-Resolution](https://research.google/pubs/handheld-multi-frame-super-resolution/). The local implementation uses a running mean of steady colour crops. No code or model from the paper was used.

See [the speed report](../bench/speed.md) for local pipeline timings. The external samples were not benchmarked.

- [MediaPipe Image Segmenter](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/image_segmenter.py) and [OpenCV guided filtering](https://github.com/opencv/opencv_contrib/blob/4.x/modules/ximgproc/src/guided_filter.cpp) informed the confidence and edge refinement in `person.py`.
- [WebXR input selection](https://github.com/immersive-web/webxr-samples/blob/main/input-selection.html) informed the controller ray handling in the viewer. Calypso computes the intersection with its board plane locally.

### Fine strokes, partial covers and reading tools

| Source | Use in Calypso | Tradeoff |
|---|---|---|
| [scikit-image v0.25.2 ridge filters](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/filters/ridges.py) (BSD-3-Clause) | The signed curvature test in `enhance.py` uses OpenCV derivatives and a closed-form 2D Hessian calculation. No source copied. | Separates nearby strokes in observed ink. It cannot infer missing letters. |
| [lecture-pdf-maker](https://github.com/ishaanseth/lecture-pdf-maker) (MIT) | Its `unoccluded_composite` inspired `StrokeHistory`. Calypso selects one whole BGR sample and resets covered pixels. | Uses two previous small scans and can delay a change by one update. |
| [Whiteboard_scanner](https://github.com/clemuuuu/Whiteboard_scanner) (MIT) | Its clipboard action inspired the viewer's PNG copy button. Implemented using the browser clipboard API. | Requires a secure browser context. Download still works without it. |
| [Handheld burst super-resolution](https://www.ipol.im/pub/art/2023/460/) | Studied subpixel sampling for the distant sheet. No external runtime or weights. | The recorded burst had little vertical movement. More frames did not recover every letter. |

### Papers, models and libraries

- CO4204 Computer Vision lecture notes, University of Sri Jayewardenepura.
- [Poe the Poet](https://github.com/nat-n/poethepoet) (MIT, dev tool, not shipped): runs the tasks in
  `pyproject.toml`.
- Z. Zhang, "A flexible new technique for camera calibration", IEEE TPAMI 22(11), 2000
  (the method behind `cv2.calibrateCamera`).
- R. Hartley, "In defense of the eight-point algorithm", IEEE TPAMI 19(6), 1997 (point
  normalisation in our DLT).

- Methods used through OpenCV or written from the published description:
  - J. Canny, "A computational approach to edge detection", IEEE TPAMI 8(6), 1986.
  - N. Otsu, "A threshold selection method from gray-level histograms", IEEE Transactions on
    Systems, Man, and Cybernetics 9(1), 1979.
  - P. J. Huber, "Robust estimation of a location parameter", Annals of Mathematical
    Statistics 35(1), 1964.
  - B. D. Lucas and T. Kanade, "An iterative image registration technique with an application
    to stereo vision", IJCAI, 1981.
  - M. A. Fischler and R. C. Bolles, "Random sample consensus", Communications of the ACM
    24(6), 1981.
- Z. Zhang and L.-W. He, "Whiteboard scanning and image enhancement", *Digital Signal
  Processing*, 17(2), 2007. Aspect ratio and focal length of a rectangle from its four
  image corners. Used in `geometry.py` (`estimate_aspect`) and `track.py` (ShapeLock).
- Microsoft "Whiteboard It" (Zhang and He) and its patents US 9875533 / US 9569689 ("Image
  processing for productivity applications") and US 9002106 (candidate background colour
  consistency): the cues behind `board_likeness` in `detect/edges.py` (bright, consistent
  interior; shape checks). Ideas only; the scoring formula is ours.
- S. Garrido-Jurado et al., "Automatic generation and detection of highly reliable fiducial
  markers under occlusion", *Pattern Recognition*, 47(6), 2014. The ArUco markers, through
  OpenCV's `cv2.aruco`.
- MediaPipe Image Segmenter, `selfie_multiclass_256x256` model (Google, Apache-2.0).
  Pretrained; downloaded by `calypso models`; optional. We do no training.
- OpenCV (Apache-2.0), NumPy (BSD-3-Clause), nanobind (BSD-3-Clause), scikit-build-core
  (Apache-2.0).

### Licence notices

The MIT licence asks that the copyright and permission notice travel with substantial portions of the
code. The full licence texts are kept in this folder:

- [`clemuuuu_Whiteboard_scanner/LICENSE`](clemuuuu_Whiteboard_scanner/LICENSE)
- [`diegosg-dev_tabula/LICENSE`](diegosg-dev_tabula/LICENSE)
- [`immersive-web_webxr-samples/LICENSE.md`](immersive-web_webxr-samples/LICENSE.md)
- [`ishaanseth_lecture-pdf-maker/LICENSE`](ishaanseth_lecture-pdf-maker/LICENSE)
- [`santhalakshminarayana_whiteboard-image-enhance/LICENSE`](santhalakshminarayana_whiteboard-image-enhance/LICENSE)

### Repositories with no licence

Ryker32/Olympus_Whiteboard, PicoPlanetDev/whiteboard-recorder and
andrewdcampbell/OpenCV-Document-Scanner state no licence. We have permission to use
them. No files were copied from them. The ideas that were used are credited above and were rewritten.

## Also studied, not used

- Projector auto-keystone projects (for example elfslmn/Auto-KeyStone-Correction,
  kamino410/procam-calibration). They rely on depth or time-of-flight sensors or on
  projected patterns, so they do not apply to a plain camera watching a whiteboard.
- [navervision/mlsd](https://github.com/navervision/mlsd) (Apache-2.0): a pretrained
  line-segment detector, a possible future baseline for the edge finder.
- [chminsta/BBRP](https://github.com/chminsta/BBRP): blackboard person removal with
  YOLO and SAM 2 (about 1.2 GB, not copied).
- [bhargavaurala/accessmath-icfhr2018](https://github.com/bhargavaurala/accessmath-icfhr2018):
  research code for handwritten content in lecture video (GPL-3.0, not copied).

## Fine pen experiments on recorded sheets

- [PyLops FISTA notes](https://pylops.readthedocs.io/en/stable/api/generated/pylops.optimization.sparsity.fista.html)
  and [implementation](https://pylops.readthedocs.io/en/stable/_modules/pylops/optimization/cls_sparsity.html)
  (LGPL-3.0, published stable documentation). We studied accelerated
  shrinkage. Our NumPy and OpenCV implementation in `enhance.py` uses a
  non-negative pen model, a blur and pixel-area projection, a fixed iteration
  count and a local coverage mask. No PyLops code or runtime is included.
- [OpenCV image alignment](https://github.com/opencv/opencv/blob/4.x/samples/cpp/image_alignment.cpp)
  (4.x, Apache-2.0). Used the ECC transform and inverse warp approach to
  compare saved views locally. The live tracker never combines different sessions.

Guided calibration reuses our ChArUco collector and printable board. The [OpenCV ChArUco example](https://github.com/opencv/opencv/blob/4.x/samples/cpp/tutorial_code/objectDetection/calibrate_camera_charuco.cpp) informed the manual capture interaction. No external code was copied.

Camera identification follows the device ordering of [OpenCV AVFoundation](https://github.com/opencv/opencv/blob/5.x/modules/videoio/src/cap_avfoundation_mac.mm) (Apache-2.0). The local lookup in `calypso/camera_id.py` uses the macOS Objective-C bridge and checks the reported name where available.

[cv2-enumerate-cameras 1.4.0](https://pypi.org/project/cv2-enumerate-cameras/1.4.0/) (MIT) is a Windows-only package dependency for Media Foundation and DirectShow device paths. No project code was copied.

The VR backgrounds in `calypso/web/index.html` are our own shaders. Their `hash` function is adapted from [Hash without Sine](https://www.shadertoy.com/view/4djSRW) by Dave Hoskins (MIT), which gives the same result on every GPU.
