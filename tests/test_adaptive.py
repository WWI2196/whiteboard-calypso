"""Camera guidance, distant writing, protection of the person region and history."""

import cv2
import numpy as np

from calypso.enhance import Cleaner
from calypso.history import History
from calypso.occlusion import StableBoard
from calypso.person import refine_person
from calypso.quality import measure

CORNERS = np.float32([[0, 0], [310, 0], [310, 210], [0, 210]])


def test_dim_pen_preserves_strokes_and_gaps():
    ink = np.zeros((210, 310), np.uint8)
    cv2.putText(ink, "Fine 806", (55, 145), 0, 0.42, 255, 1, cv2.LINE_AA)
    paper = np.full_like(ink, 100)
    cv2.putText(paper, "Test", (65, 69), 0, 1.3, 12, 4)
    x = cv2.GaussianBlur(paper - ink * (5 / 255), (0, 0), 0.9)
    x += np.random.default_rng(32).normal(0, 0.2, x.shape)
    image = cv2.cvtColor(np.float32(x), cv2.COLOR_GRAY2BGR)
    scan = Cleaner("scan")
    scan.quality = measure(image, CORNERS)
    out = scan.scan_small(image, (310, 210))[:, :, 0]
    gaps = (ink < 10) & (cv2.dilate(ink, np.ones((3, 3), np.uint8)) > 200)
    assert (out[ink > 160] < 170).mean() > 0.75
    assert (out[gaps] > 160).mean() > 0.9
    assert (out[160:] < 210).mean() < 0.001
    assert scan.quality.limited and "light" in scan.quality.hint


def test_setup_readings_use_sensor_scale_and_detect_clipping_and_blur():
    image = np.full((210, 310, 3), 175, np.uint8)
    assert measure(image, CORNERS).edge is None
    cv2.putText(image, "Focus", (40, 100), 0, 2, (10,) * 3, 6)
    assert measure(image, CORNERS).focus == "Defined"
    assert measure(cv2.GaussianBlur(image, (0, 0), 3), CORNERS).focus == "Soft"
    assert "squarely" in measure(image, CORNERS, 66).hint
    image[105:170, 140:260] = 255
    q = measure(cv2.resize(image, (1240, 840)), CORNERS, 35)
    assert q.glare > 0.08 and "reflection" in q.hint
    assert q.width == 310 and q.height == 210 and q.public()["angle"] == 35


def test_person_confidence_requires_connected_core():
    image = np.full((120, 200, 3), 195, np.uint8)
    prob = np.zeros(image.shape[:2], np.float32)
    prob[20:120, 30:90] = 0.94
    prob[50:75, 90:135] = 0.4
    prob[35:65, 150:180] = 0.4
    image[prob > 0] = 80
    mask = refine_person(prob, image)
    assert mask[63, 122] and not mask[50, 160]


def test_stopped_presenter_model_misses_and_writing_beside_them():
    sb = StableBoard()
    initial = np.full((400, 640, 3), 195, np.uint8)
    initial[205:212, 80:290] = 30
    now = initial.copy()
    mask = np.zeros(initial.shape[:2], bool)
    mask[95:, 90:245] = True
    now[mask] = 178
    now[178:221, 245:257] = 179
    now[180:185, 420:530] = 30
    for i in range(70):
        img = initial if i < 12 else now
        detected = mask if i >= 12 and i != 40 else np.zeros_like(mask)
        kept = sb.update(img, img, i / 8, detected)
        if i == 40:
            assert kept[208, 121, 0] == 30
    assert np.array_equal(kept[:, :290], initial[:, :290])
    assert kept[182, 450, 0] == 30
    clear = initial.copy()
    clear[180:185, 420:530] = 30
    for i in range(70, 90):
        kept = sb.update(clear, clear, i / 8, np.zeros_like(mask))
    assert sb.person_mask((640, 400)) is None
    assert np.array_equal(kept, clear)


def test_pause_saves_new_writing_once_after_person_leaves():
    h = History()
    page = np.full((400, 640, 3), 255, np.uint8)
    h.update(page, 0)
    page[40:48, 50:180] = (30, 180, 200)
    for i in range(1, 7):
        assert h.update(page, i / 2, obstructed=(i == 5)) is None
    page[80:88, 50:180] = 16
    for i in range(7, 12):
        assert h.update(page, i / 2) is None
    assert h.update(page, 6) == "writing"
    assert h.update(page, 40) is None
    assert len(h.items) == 1


def test_previews_and_pdf_do_not_displace_saved_pages(tmp_path):
    from types import SimpleNamespace

    from calypso.cli import _export_pdf

    h = History(max_items=1)
    page = np.full((400, 640, 3), 255, np.uint8)
    snap = h.add(page)
    thumb = cv2.imdecode(np.frombuffer(h.jpeg(snap.id, preview=True), np.uint8), cv2.IMREAD_COLOR)
    assert thumb.shape[:2] == (165, 264)
    assert h.image(0).shape == page.shape
    pipe = SimpleNamespace(history=h, stable=SimpleNamespace(board=page))
    pdf, count = _export_pdf(pipe, None, tmp_path / "board.pdf")
    assert b"/Count 2" in pdf.read_bytes() and count == 2
    assert h.items == [snap]
