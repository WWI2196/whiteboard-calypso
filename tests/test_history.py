"""Board history: snapshots before erasures, periodic states, rewind data and the lecture PDF."""

import json
import re
import urllib.request

import cv2
import numpy as np
import pytest

from calypso.history import History, ink_mask, lost_fraction, write_pdf
from scenes import BOARD_H, BOARD_W, MARGIN, MARKER, QUAD_30, board_image, render

LINES = ["first line of notes", "second line x^2 + 1", "third: H = K[R|t]", "fourth line, the end"]


def written(n_lines, erased=()):
    """Return a clean board with the first n lines written and selected lines erased."""
    b = np.full((600, 800, 3), 255, np.uint8)
    for i in range(n_lines):
        if i not in erased:
            cv2.putText(
                b, LINES[i], (40, 100 + 130 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 30, 30), 4
            )
    return b


def feed(h, frames, t0=0.0, dt=0.25, epoch=0):
    saved = []
    for k, f in enumerate(frames):
        kind = h.update(f, now=t0 + k * dt, epoch=epoch)
        if kind:
            saved.append(kind)
    return saved


def test_lost_fraction_ignores_small_shifts():
    a = ink_mask(written(2))
    shifted = np.roll(a, 2, axis=1)
    assert lost_fraction(a, shifted)[0] < 0.02
    assert lost_fraction(a, ink_mask(written(0)))[0] == pytest.approx(1.0)


def test_writing_only_adds_no_pre_erase():
    h = History(every_seconds=1000)
    frames = [written(1 + k // 8) for k in range(32)]  # four lines, one by one
    assert "pre-erase" not in feed(h, frames)


def test_erasing_a_region_saves_the_board_before_it():
    h = History(every_seconds=1000)
    frames = [written(4)] * 10 + [written(4, erased=(2, 3))] * 10
    assert feed(h, frames) == ["pre-erase"]
    snap = h.items[0]
    img = h.image(0)
    before = ink_mask(img)[300 // 4 : 600 // 4]  # Erase the lines in the lower half
    assert before.mean() > 0.02  # The pre-erase snapshot still contains those lines
    assert snap.kind == "pre-erase"


def test_one_frame_flicker_is_not_an_erase():
    h = History(every_seconds=1000)
    frames = [written(4)] * 6 + [written(0)] + [written(4)] * 6
    assert feed(h, frames) == []


def test_board_reset_is_not_an_erase():
    """A reset of the kept board starts a new comparison and saves nothing."""
    h = History(every_seconds=1000)
    feed(h, [written(4)] * 6, epoch=0)
    assert feed(h, [written(0)] * 6, t0=10, epoch=1) == []


def test_periodic_snapshots_only_when_changed():
    h = History(every_seconds=2.0)
    assert feed(h, [written(2)] * 40) == ["periodic"]  # Ten unchanged seconds add no snapshot
    assert feed(h, [written(3)] * 12, t0=20) == ["periodic"]  # One new line adds one snapshot


def test_dark_mode_ink():
    dark = 255 - written(2)
    assert ink_mask(dark, dark=True).mean() == pytest.approx(ink_mask(written(2)).mean(), abs=0.002)


def test_memory_cap_drops_oldest_periodic_first():
    h = History(max_items=3)
    h.add(written(1), "pre-erase")
    for k in range(4):
        h.add(written(k % 4 + 1), "periodic")
    assert len(h.items) == 3 and h.items[0].kind == "pre-erase"


def test_pdf_structure():
    imgs = [written(1), written(3)[:300]]
    pages = [(cv2.imencode(".jpg", im)[1].tobytes(), (im.shape[1], im.shape[0])) for im in imgs]
    pdf = write_pdf(pages)
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    xref = int(re.search(rb"startxref\n(\d+)", pdf).group(1))
    assert pdf[xref : xref + 4] == b"xref"
    offsets = [int(x) for x in re.findall(rb"(\d{10}) 00000 n", pdf)]
    for k, off in enumerate(offsets, 1):  # Each PDF offset points to its object
        assert pdf[off : off + len(f"{k} 0 obj")] == f"{k} 0 obj".encode()
    assert b"/Count 2" in pdf and pdf.count(b"/DCTDecode") == 2
    assert pages[0][0] in pdf


def _pipeline():
    from calypso.pipeline import Pipeline
    from scenes import load_strong as load

    s = load("classroom")
    s.board.size_cm, s.board.marker_cm, s.board.margin_cm = f"{BOARD_W}x{BOARD_H}", MARKER, MARGIN
    s.history.every_seconds = 1000
    s.output.long_side = 800
    return Pipeline(s.validate())


def test_pipeline_write_then_erase_takes_pre_erase_snapshot():
    """Erasing two lines in a camera scene saves the board as it was before."""
    full = board_image()
    wiped = full.copy()
    wiped[440:800, 140:1080] = 245  # erase the 2nd and 3rd lines
    pipe = _pipeline()
    t = 0.0
    for k in range(48):  # 4 s at 12 fps, written board
        pipe.process(render(QUAD_30, board=full, seed=k).frame, now=t)
        t += 1 / 12
    kinds = []
    for k in range(60):  # 5 s, wiped
        r = pipe.process(render(QUAD_30, board=wiped, seed=100 + k).frame, now=t)
        t += 1 / 12
        kinds.append(r.saved)
    assert "pre-erase" in kinds
    snap = pipe.history.image([i.kind for i in pipe.history.items].index("pre-erase"))
    h = snap.shape[0]
    assert (
        ink_mask(snap)[int(0.5 * h / 4) : int(0.85 * h / 4)].mean() > 0.01
    )  # Recover the erased lines from history


def test_server_history_endpoints():
    from calypso.serve import BoardServer

    h = History()
    h.add(written(2), "pre-erase")
    srv = BoardServer("127.0.0.1", 0, history=h).start()
    try:
        base = f"http://127.0.0.1:{srv.port}"
        idx = json.loads(urllib.request.urlopen(base + "/history.json").read())
        assert idx[0]["kind"] == "pre-erase"
        jpg = urllib.request.urlopen(f"{base}/history/{idx[0]['id']}.jpg").read()
        assert cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR).shape == (600, 800, 3)
        assert urllib.request.urlopen(base + "/lecture.pdf").read().startswith(b"%PDF")
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/history/999.jpg")
    finally:
        srv.stop()


def test_export_command_writes_pdf(tmp_path):
    from calypso.cli import main

    full = board_image()
    wiped = full.copy()
    wiped[440:800, 140:1080] = 245
    clip = tmp_path / "lecture.mp4"
    out = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (960, 540))
    q = (np.float32(QUAD_30) / 2).tolist()
    for k in range(80):
        out.write(render(q, board=full if k < 40 else wiped, seed=k, size=(960, 540)).frame)
    out.release()
    pdf = tmp_path / "lecture.pdf"
    assert (
        main(
            [
                "export",
                "--source",
                str(clip),
                "--pdf",
                str(pdf),
                "--board",
                "120x90",
                "--marker",
                "10",
                "--margin",
                "2",
            ]
        )
        == 0
    )
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF") and int(re.search(rb"/Count (\d+)", data).group(1)) >= 2
