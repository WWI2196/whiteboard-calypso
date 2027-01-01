"""Board history: saved board states, pre-erase snapshots and the lecture PDF.

```mermaid
flowchart LR
    KEPT["Kept board"] -->|2 Hz| INK["Ink mask"]
    INK --> CMP{"vs reference"}
    CMP -->|"ink only added"| ADV["reference = now"]
    CMP -->|"region lost half its ink"| PRE["save pre-erase"]
    CMP -->|"new writing followed by a pause"| NOTE["save writing"]
    CMP -->|"every 30 s if changed"| PER["save periodic"]
```

Erase rule adapted from ishaanseth/lecture-pdf-maker: ink in the reference with no ink near
it now counts as lost. Their tool works on a finished video; this one runs live. The
reference follows the board while ink is only added and is held while ink disappears.
Ink is measured on the person-free kept board, and any StableBoard reset (`epoch`) starts
a fresh comparison. The PDF writer embeds the JPEGs directly, no PDF library.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np


def board_jpeg(board: np.ndarray, quality: int) -> bytes:
    """Keep full chroma resolution for thin strokes in the stream and PDF."""
    options = [cv2.IMWRITE_JPEG_QUALITY, quality,
               cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, data = cv2.imencode(".jpg", board, options)
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()


@dataclass
class Snapshot:
    """One saved board picture."""
    id: int
    t: float            # wall clock (time.time())
    kind: str           # periodic | writing | pre-erase | manual | final
    jpeg: bytes
    size: tuple[int, int]
    ink: float          # fraction of the board covered by ink
    preview: bytes = b""


def ink_mask(board: np.ndarray, dark: bool = False, scale: int = 4) -> np.ndarray:
    """Ink mask of a cleaned board at 1/scale size. Uses the min channel on light boards
    so pale colours count, the max channel on dark ones."""
    h, w = board.shape[:2]
    small = cv2.resize(board, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA)
    if dark:
        return small.max(axis=2) > 65
    return small.min(axis=2) < 190


def lost_fraction(ref: np.ndarray, cur: np.ndarray, grid=(4, 3), min_ink: float = 0.003,
                  kernel: np.ndarray | None = None) -> tuple[float, float]:
    """Share of `ref` ink with no `cur` ink nearby: (whole board, worst region).
    Regions with too little ink are skipped."""
    k = np.ones((5, 5), np.uint8) if kernel is None else kernel
    near = cv2.dilate(cur.astype(np.uint8), k) > 0
    lost = ref & ~near
    total = int(ref.sum())
    whole = lost.sum() / total if total > min_ink * ref.size else 0.0
    gx, gy = grid
    h, w = ref.shape
    worst = 0.0
    for j in range(gy):
        for i in range(gx):
            sl = (slice(j * h // gy, (j + 1) * h // gy), slice(i * w // gx, (i + 1) * w // gx))
            n = int(ref[sl].sum())
            if n > min_ink * ref.size:
                worst = max(worst, lost[sl].sum() / n)
    return float(whole), float(worst)


class History:
    """Saves the board from time to time. When somebody wipes it, the board as it was before is saved."""

    def __init__(self, every_seconds: float = 30.0, sample_hz: float = 2.0,
                 erase_fraction: float = 0.5, sustain: int = 2, hold_seconds: float = 10.0,
                 max_items: int = 300, quality: int = 85, dark: bool = False):
        """every_seconds: how often to save. erase_fraction: how much ink must go to count as wiped."""
        self.every = every_seconds
        self.dt = 1.0 / sample_hz
        self.erase_fraction = erase_fraction
        self.sustain = sustain
        self.hold = hold_seconds
        self.max_items = max_items
        self.quality = quality
        self.dark = dark
        self.items: list[Snapshot] = []
        self._next_id = 1
        self._epoch = None
        self._restart()

    def _restart(self) -> None:
        """Another board: compare from the beginning again."""
        self._ref = None            # Saved board image, ink mask and ink fraction
        self._held_since = None
        self._losing = 0
        self._last_sample = -1e9
        self._last_saved_mask = None
        self._last_periodic = None
        self._baseline = self._pending = None

    def pause(self):
        """A gap in visibility does not count toward the writing pause."""
        self._pending = None
        self._losing = 0

    def update(self, board: np.ndarray, now: float | None = None, epoch: int = 0,
               obstructed: bool = False) -> str | None:
        """Feed the kept board. Returns the kind of snapshot saved, or None."""
        now = time.monotonic() if now is None else now
        if epoch != self._epoch:                       # Reset comparisons when the saved board is reset
            self._epoch = epoch
            self._restart()
        if obstructed:
            self.pause()
            return None
        if now - self._last_sample < self.dt:
            return None
        self._last_sample = now
        mask = ink_mask(board, self.dark)
        ink = float(mask.mean())
        if self._ref is not None and self._ref[1].shape != mask.shape:
            self._restart()
            self._last_sample = now
        if self._ref is None:
            self._baseline = mask
            self._ref = (board.copy(), mask, ink)
            self._last_periodic = now
            return None
        ref_board, ref_mask, ref_ink = self._ref
        whole, region = lost_fraction(ref_mask, mask)
        saved = None
        if whole >= self.erase_fraction or region >= self.erase_fraction:
            self._losing += 1
            if self._losing >= self.sustain:            # Ignore changes that last only one sample
                self.add(ref_board, "pre-erase", ink=ref_ink, mask=ref_mask)
                saved = "pre-erase"
                self._ref = (board.copy(), mask, ink)
                self._losing, self._held_since = 0, None
        elif whole < 0.05 and region < 0.15:
            self._ref = (board.copy(), mask, ink)       # Advance the reference when ink is added
            self._losing, self._held_since = 0, None
        else:
            self._losing = 0
            if self._held_since is None:
                self._held_since = now                  # Keep the reference from before the erasure
            elif now - self._held_since > self.hold:
                self._ref = (board.copy(), mask, ink)   # Accept a small persistent decrease in ink
                self._held_since = None
        if saved is None and now - self._last_periodic >= self.every:
            self._last_periodic = now
            if self._changed_since_saved(mask):
                self.add(board, "periodic", ink=ink, mask=mask)
                saved = "periodic"
        if saved or self._losing or self._held_since is not None:
            self._pending = None
            if saved:
                self._baseline = mask
        elif self._settled_writing(mask, now):
            self.add(board, "writing", ink=ink, mask=mask)
            self._last_periodic = now
            saved = "writing"
        return saved

    def _settled_writing(self, mask, now):
        """Wait for a pause after new strokes. Ignore small edge and registration changes."""
        kernel = np.ones((3, 3), np.uint8)

        def added(current, previous):
            """How many ink pixels are new."""
            near = cv2.dilate(previous.astype(np.uint8), kernel)
            return np.count_nonzero(current & (near == 0))

        if self._baseline.shape != mask.shape:
            self._baseline = mask
            self._pending = None
        if added(mask, self._baseline) < max(12, .001 * mask.size):
            self._pending = None
            return False
        if self._pending is not None:
            candidate, since = self._pending
            if added(mask, candidate) + added(candidate, mask) < max(5, .00025 * mask.size):
                return now - since >= 2.5
        self._pending = (mask, now)
        return False

    def _changed_since_saved(self, mask: np.ndarray) -> bool:
        """Is there more than 3% new or missing ink since the last saved picture?"""
        if self._last_saved_mask is None:
            return mask.mean() > 0.001
        if self._last_saved_mask.shape != mask.shape:
            return True
        lost, _ = lost_fraction(self._last_saved_mask, mask)
        gained, _ = lost_fraction(mask, self._last_saved_mask)
        return lost > 0.03 or gained > 0.03

    def add(self, board: np.ndarray, kind: str = "manual", ink: float | None = None,
            mask: np.ndarray | None = None) -> Snapshot:
        """Save this board as a JPEG, with a small preview. If the list is full, drop an old one."""
        mask = ink_mask(board, self.dark) if mask is None else mask
        snap = Snapshot(self._next_id, time.time(), kind, board_jpeg(board, self.quality),
                        (board.shape[1], board.shape[0]), float(mask.mean()) if ink is None else ink)
        # Send small previews to limit bandwidth when browsing long sessions.
        scale = min(1., 264 / max(snap.size))
        size = tuple(max(1, round(x * scale)) for x in snap.size)
        snap.preview = board_jpeg(cv2.resize(board, size, interpolation=cv2.INTER_AREA), 80)
        self._next_id += 1
        self.items.append(snap)
        if kind != "final":
            self._last_saved_mask = self._baseline = mask
            self._pending = None
        if len(self.items) > self.max_items:            # drop oldest periodic first
            drop = next((i for i, s in enumerate(self.items) if s.kind in ("periodic", "writing")), 0)
            del self.items[drop]
        return snap

    # History access for viewing and export
    def index(self) -> list[dict]:
        """The list of saved boards, for the web page."""
        return [{"id": s.id, "t": s.t, "clock": time.strftime("%H:%M:%S", time.localtime(s.t)),
                 "kind": s.kind, "ink": round(s.ink, 4)} for s in list(self.items)]

    def jpeg(self, snap_id: int, preview: bool = False) -> bytes | None:
        """One saved board by its number."""
        return next((s.preview if preview else s.jpeg for s in list(self.items)
                     if s.id == snap_id), None)

    def image(self, i: int) -> np.ndarray:
        """One saved board as a picture we can work with."""
        return cv2.imdecode(np.frombuffer(self.items[i].jpeg, np.uint8), cv2.IMREAD_COLOR)

    def pdf_bytes(self, final: np.ndarray | None = None) -> bytes:
        """All saved boards as one PDF."""
        pages = [(s.jpeg, s.size) for s in list(self.items)]
        if final is not None:
            pages.append((board_jpeg(final, self.quality), final.shape[1::-1]))
        return write_pdf(pages)


def write_pdf(pages: list[tuple[bytes, tuple[int, int]]], page_width_pt: float = 842.0) -> bytes:
    """PDF with one JPEG per page. Pages are 842 pt wide (A4 long side), image aspect."""
    objs: list[bytes] = []          # object k (1-based) = objs[k-1]
    kids = []
    for i, (jpeg, (w, h)) in enumerate(pages):
        page_no, content_no, image_no = 3 + 3 * i, 4 + 3 * i, 5 + 3 * i
        pw, ph = page_width_pt, page_width_pt * h / w
        draw = f"q {pw:.2f} 0 0 {ph:.2f} 0 0 cm /Im0 Do Q".encode()
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.2f} {ph:.2f}] "
                    f"/Resources << /XObject << /Im0 {image_no} 0 R >> >> "
                    f"/Contents {content_no} 0 R >>".encode())
        objs.append(b"<< /Length %d >>\nstream\n" % len(draw) + draw + b"\nendstream")
        objs.append(f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB "
                    f"/BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpeg)} >>\nstream\n".encode()
                    + jpeg + b"\nendstream")
        kids.append(f"{page_no} 0 R")
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()] + objs
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for k, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{k} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)
