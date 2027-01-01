"""Optional person segmentation with a pretrained MediaPipe model.

The MediaPipe Tasks ImageSegmenter runs the selfie_multiclass_256x256 model (Google, Apache-2.0), as
in ishaanseth/lecture-pdf-maker. The model is used without further training.

Install it with `uv sync --extra person` and download the model with `calypso models`. Without the
model, StableBoard detects people from motion alone.
"""

from __future__ import annotations

import importlib.util
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .geometry import shrink

MODEL_NAME = "selfie_multiclass_256x256.tflite"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/latest/" + MODEL_NAME
)
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def download_model(dest_dir: Path = MODEL_DIR) -> Path:
    """Download the segmentation model if it is not present."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / MODEL_NAME
    if not dest.exists():
        print(f"downloading {MODEL_URL}")
        urllib.request.urlretrieve(MODEL_URL, dest)
    return dest


def available() -> bool:
    """Return whether the model and MediaPipe are installed, without importing MediaPipe."""
    return (MODEL_DIR / MODEL_NAME).is_file() and importlib.util.find_spec("mediapipe") is not None


def refine_person(probability, image, threshold=0.5, soft=False):
    """Refine the low-resolution confidence of the model with the edges of the camera image.

    A thin finger can have a lower confidence than the palm. Weak pixels are accepted only when they
    connect to a confident region, because isolated weak shapes are often writing or shadows.

    With `soft`, an outline with soft edges from 0 to 1 is also returned for drawing.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    prob = cv2.resize(probability, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    filtered = cv2.ximgproc.guidedFilter(gray, prob, 4, 100.0)
    weak = np.uint8(filtered >= threshold * 0.58)
    _, labels = cv2.connectedComponents(weak)
    seeds = np.unique(labels[filtered >= threshold])
    seeds = seeds[seeds != 0]
    if not seeds.size:
        mask, edge = np.zeros_like(weak), np.zeros_like(filtered)
    else:
        mask = np.uint8(np.isin(labels, seeds))
        edge = np.clip((filtered - 0.3) / 0.25, 0, 1) * mask
    return (mask, edge) if soft else mask


def board_in_shadow(mask: np.ndarray, raw: np.ndarray, kept: np.ndarray) -> np.ndarray | None:
    """Return the parts of a person mask that are only a shadow on the board, or None.

    The model can include the shadow between an arm and a face, which would delay the writing there.
    A shadow is smooth and neutral, like a plain grey shirt, but existing writing remains visible
    through it. `mask`, `raw` (camera) and `kept` (clean board) have the size of the board.
    """
    size = 480, max(8, round(480 * raw.shape[0] / raw.shape[1]))
    inside = cv2.resize(np.uint8(mask), size, interpolation=cv2.INTER_NEAREST)
    x, y, w, h = cv2.boundingRect(inside)
    small = shrink(raw, size)
    bare = small[::4, ::4][inside[::4, ::4] == 0]
    if not w or len(bare) < 50:
        return None
    paper = np.maximum(np.percentile(bare, 60, axis=0), 1)
    part = np.s_[y : y + h, x : x + w]
    small, old, inside = small[part], shrink(kept, size)[part], inside[part]
    # Identify smooth regions whose luminance matches bare board.
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bare = cv2.GaussianBlur(np.float32(cv2.morphologyEx(small, cv2.MORPH_CLOSE, disk)), (0, 0), 1.2)
    b, g, r = cv2.split(bare / np.float32(paper))
    high, low = cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r)
    level = cv2.log(cv2.max(high, 0.02))
    plain = (cv2.absdiff(level, cv2.GaussianBlur(level, (0, 0), 3)) < 0.05) & (
        high - low < 0.14 * high
    )
    plain = np.uint8(plain & (high > 0.3) & (high < 1.1)) & inside
    plain = cv2.morphologyEx(plain, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    if not plain.any():
        return None

    def strokes(board):
        """Isolate pen strokes with a difference of Gaussians."""
        tone = cv2.log(np.float32(cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)) + 8)
        return cv2.GaussianBlur(tone, (0, 0), 1) - cv2.GaussianBlur(tone, (0, 0), 4)

    # Check whether the original writing remains visible.
    now, then, box = strokes(small), strokes(old), (19, 19)
    ink = cv2.blur(then * then, box)
    alike = cv2.blur(now * then, box) / np.sqrt(np.maximum(ink * cv2.blur(now * now, box), 1e-12))
    written = (ink > 3e-4) & (plain > 0)
    n, parts = cv2.connectedComponents(plain)
    both = np.bincount(parts[written], minlength=n)
    seen = np.bincount(parts[written & (alike > 0.5)], minlength=n)
    board = (seen > 300) & (seen > 0.5 * both)
    board[0] = False
    if not board.any():
        return None
    found = np.zeros(size[::-1], np.uint8)
    clear = cv2.dilate(np.uint8(board[parts]), np.ones((5, 5), np.uint8)) & inside
    # Soft shadow boundaries can leave a thin grey residual. Hands usually produce wider or
    # chromatic changes.
    rest = inside & (1 - clear)
    rim = rest & (
        1
        - cv2.dilate(
            cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8)),
            np.ones((3, 3), np.uint8),
        )
    )
    rim &= np.uint8((high - low < 0.14 * high) & (high > 0.3)) & cv2.dilate(
        clear, np.ones((21, 21), np.uint8)
    )
    found[part] = clear | rim
    return cv2.resize(found, mask.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0


class PersonSegmenter:
    """Person segmentation with the pretrained MediaPipe model."""

    def __init__(
        self,
        model: Path | None = None,
        threshold: float = 0.5,
        dilate_px: int = 5,
        work_width: int = 640,
    ):
        """Load the model. `dilate_px` widens the mask as a safety margin."""
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:
            raise RuntimeError(
                "Person segmentation needs MediaPipe: run `uv run poe install-person`"
            ) from exc
        model = Path(model) if model else MODEL_DIR / MODEL_NAME
        if not model.exists():
            raise RuntimeError(
                f"Segmentation model not found at {model}; run `calypso models` once."
            )
        self.mp = mp
        opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=model.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self.seg = vision.ImageSegmenter.create_from_options(opts)
        self.threshold = threshold
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2)
        self.work_width = work_width
        self._t0 = time.monotonic()
        self._last_ts = -1
        self.soft = None  # Soft foreground mask at work_width
        self.last = None  # Previous foreground mask in camera pixels

    def frame_mask(self, frame: np.ndarray) -> np.ndarray:
        """Return a Boolean person mask at frame size."""
        h, w = frame.shape[:2]
        sw = min(self.work_width, w)
        small = cv2.cvtColor(shrink(frame, (sw, int(sw * h / w))), cv2.COLOR_BGR2RGB)
        ts = int((time.monotonic() - self._t0) * 1000)
        ts = max(
            ts, self._last_ts + 1
        )  # MediaPipe VIDEO mode requires strictly increasing timestamps
        self._last_ts = ts
        # Use one minus the model's per-pixel background confidence as foreground confidence.
        res = self.seg.segment_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=small), ts
        )
        person = 1.0 - np.squeeze(
            res.confidence_masks[0].numpy_view()
        )  # Class 0 represents the background
        mask, self.soft = refine_person(
            person, cv2.cvtColor(small, cv2.COLOR_RGB2BGR), self.threshold, soft=True
        )
        m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.dilate(m, self.kernel).astype(bool)

    def close(self):
        """Release the model."""
        self.seg.close()

    def board_matte(
        self, frame_size: tuple[int, int], corners: np.ndarray, size: tuple[int, int]
    ) -> np.ndarray:
        """Return the person's share of every board pixel, from 0 to 1, for the latest frame.

        The protective masks are wider than the person. This one follows the outline closely.
        """
        from .track import warp_board

        half = (max(8, size[0] // 2), max(8, size[1] // 2))
        scale = np.float32(self.soft.shape[::-1]) / np.float32(frame_size)
        matte = warp_board(self.soft, corners * scale, half)
        # Close gaps caused by light clothing that resembles the board.
        solid = np.uint8(matte > 0.5)
        shapes, _ = cv2.findContours(1 - solid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        holes = np.zeros_like(solid)
        cv2.drawContours(
            holes, [c for c in shapes if cv2.contourArea(c) < 0.01 * solid.size], -1, 1, -1
        )
        matte = cv2.GaussianBlur(np.maximum(matte, np.float32(holes)), (0, 0), 1.5)
        return cv2.resize(matte, size, interpolation=cv2.INTER_LINEAR)

    def board_mask(
        self, frame: np.ndarray, corners: np.ndarray, size: tuple[int, int]
    ) -> np.ndarray:
        """Return the person mask in the coordinates of the rectified board."""
        from .track import warp_board

        self.last = self.frame_mask(frame)
        m = self.last.astype(np.uint8) * 255
        return warp_board(m, corners, size, interpolation=cv2.INTER_NEAREST) > 0
