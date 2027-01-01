"""Camera calibration, lens correction and the DLT, on rendered views."""

import cv2
import numpy as np
import pytest

from calypso.calibrate import (
    Calibration,
    Collector,
    Undistorter,
    decompose_projection,
    dlt_projection_matrix,
    make_charuco_sheet,
)
from calypso.detect import BoardFinder
from calypso.pipeline import Pipeline
from calypso.settings import load
from scenes import (
    MARGIN,
    MARKER,
    QUAD_30,
    camera_corners,
    corner_error,
    distort_frame,
    lens_matrix,
    render,
)

SIZE = (1920, 1080)
K = lens_matrix(1400.0, SIZE)
DIST = np.array([-0.25, 0.08, 0.0, 0.0, 0.0])
POSES = [
    (0, 0, (0, 0)),
    (25, 10, (-8, 4)),
    (-25, -10, (8, -4)),
    (35, -15, (5, 6)),
    (-35, 15, (-5, -6)),
    (15, 25, (10, 0)),
    (-15, -25, (-10, 0)),
    (30, 0, (0, 8)),
    (-30, 0, (0, -8)),
    (0, 30, (12, 5)),
    (0, -30, (-12, -5)),
    (20, 20, (-6, 7)),
    (-20, -20, (6, -7)),
    (40, 5, (3, -3)),
    (-40, -5, (-3, 3)),
]


def sheet_view(yaw, pitch, shift, seed=0):
    """Render a view of the calibration sheet."""
    sheet = cv2.cvtColor(make_charuco_sheet(dpi=150), cv2.COLOR_GRAY2BGR)
    h, w = sheet.shape[:2]
    corners = camera_corners(
        yaw,
        pitch,
        distance_cm=55,
        shift=shift,
        f=K[0, 0],
        size=SIZE,
        board_cm=(w / 150 * 2.54, h / 150 * 2.54),
    )
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), corners)
    frame = np.full((SIZE[1], SIZE[0], 3), 110, np.uint8)
    cv2.warpPerspective(
        sheet, Hm, SIZE, dst=frame, borderMode=cv2.BORDER_TRANSPARENT, flags=cv2.INTER_AREA
    )
    frame = distort_frame(frame, K, DIST)
    noise = np.random.default_rng(seed).normal(0, 2, frame.shape)
    return np.clip(frame + noise, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def calibration():
    """Calibrate the camera from rendered views."""
    col = Collector()
    for i, (yaw, pitch, shift) in enumerate(POSES):
        col.add(sheet_view(yaw, pitch, shift, i))
    return col.calibrate()


def test_sheet_is_fully_detected():
    corners, ids = Collector().detect(sheet_view(0, 0, (0, 0)))
    assert ids is not None and len(ids) == 24  # (7 - 1) x (5 - 1) inner corners


def test_calibration_recovers_the_lens(calibration):
    c = calibration
    assert c.views >= 12
    assert c.rms < 0.5
    assert c.K[0, 0] == pytest.approx(1400, rel=0.02)
    assert c.K[0, 2] == pytest.approx(960, abs=15)
    assert c.dist.ravel()[0] == pytest.approx(DIST[0], abs=0.04)


def test_collector_skips_repeated_views():
    col = Collector()
    assert col.add(sheet_view(0, 0, (0, 0)))
    assert not col.add(sheet_view(0, 0, (0, 0), seed=5))


def test_undistortion_straightens_the_board_for_the_edge_finder():
    sc = render(QUAD_30, markers=False, lens=(K, DIST))
    raw = BoardFinder("edges").find(sc.frame)
    und = Undistorter(Calibration(K, DIST, SIZE, 0.0, 0), SIZE)
    fixed = BoardFinder("edges").find(und(sc.frame))
    assert corner_error(fixed.corners, sc.ideal) < 3
    assert raw is None or corner_error(raw.corners, sc.ideal) > 8
    assert corner_error(und.points(sc.corners), sc.ideal) < 0.1


def test_pipeline_with_calibration_file(tmp_path):
    path = tmp_path / "cam.json"
    Calibration(K, DIST, SIZE, 0.2, 15).save(path)
    s = load("classroom")
    s.camera.calibration = str(path)
    s.board.size_cm, s.board.marker_cm, s.board.margin_cm = "120x90", MARKER / 10, MARGIN / 10
    pipe = Pipeline(s.validate())
    corners = camera_corners(40, 8, distance_cm=280, f=K[0, 0])
    for k in range(4):
        r = pipe.process(render(corners, seed=k, lens=(K, DIST)).frame, now=k / 30)
    assert r.frame is not None and "undistort" in r.timings
    assert corner_error(r.corners, corners) < 3
    assert r.pose.source == "calibrated"
    assert r.pose.distance_cm == pytest.approx(280, rel=0.03)


def test_calibration_file_round_trip_and_scaling(tmp_path):
    c = Calibration(K, DIST, SIZE, 0.3, 12)
    c.save(tmp_path / "c.json")
    d = Calibration.load(tmp_path / "c.json")
    assert np.allclose(d.K, K) and np.allclose(d.dist.ravel(), DIST) and d.image_size == SIZE
    half = d.scaled_to((960, 540))
    assert half.K[0, 0] == pytest.approx(700) and half.K[1, 2] == pytest.approx(270)
    with pytest.raises(ValueError):
        d.scaled_to((640, 480))


def test_missing_calibration_file_is_rejected():
    s = load("classroom")
    s.camera.calibration = "no/such/file.json"
    with pytest.raises(ValueError):
        s.validate()


def test_dlt_recovers_the_camera_from_a_cube():
    """Known points on a cube determine P = K [R | t] by SVD and RQ decomposition."""
    g = np.linspace(0, 20, 5)
    cube = np.array(
        [
            [x, y, z]
            for x in g
            for y in g
            for z in g
            if (x in (0, 20)) + (y in (0, 20)) + (z in (0, 20)) >= 2
        ],
        np.float64,
    )
    R, _ = cv2.Rodrigues(np.array([0.3, -0.5, 0.1]))
    t = np.array([-10.0, -5.0, 90.0])
    Kt = np.array([[1200.0, 0, 950], [0, 1180.0, 530], [0, 0, 1]])
    x = (Kt @ (R @ cube.T + t[:, None])).T
    x = x[:, :2] / x[:, 2:] + np.random.default_rng(0).normal(0, 0.2, (len(cube), 2))
    K2, R2, t2 = decompose_projection(dlt_projection_matrix(cube, x))
    assert np.allclose(K2, Kt, rtol=0.01, atol=3)
    angle = np.degrees(np.arccos(np.clip((np.trace(R2.T @ R) - 1) / 2, -1, 1)))
    assert angle < 0.5
    assert np.allclose(t2, t, atol=1.5)
    Kc, Rc, _, _, _, _, _ = cv2.decomposeProjectionMatrix(dlt_projection_matrix(cube, x))
    assert np.allclose(
        np.abs(K2), np.abs(Kc / Kc[2, 2]), rtol=1e-6, atol=1e-6
    )  # OpenCV leaves K[2,2] = -1


def test_dlt_needs_six_points():
    with pytest.raises(ValueError):
        dlt_projection_matrix(np.zeros((5, 3)), np.zeros((5, 2)))


def test_calibrate_command_on_a_recorded_video(tmp_path, capsys):
    """The command reads a compressed video, selects distinct views and writes the JSON file."""
    from calypso.cli import main

    video = tmp_path / "sheet.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, SIZE)
    for i, (yaw, pitch, shift) in enumerate(POSES):
        f = sheet_view(yaw, pitch, shift, i)
        for _ in range(3):
            vw.write(f)
    vw.release()
    out = tmp_path / "cam.json"
    assert main(["calibrate", "--source", str(video), "--headless", "--out", str(out)]) == 0
    c = Calibration.load(out)
    assert c.views >= 12
    assert c.K[0, 0] == pytest.approx(1400, rel=0.03)
    assert "reprojection error" in capsys.readouterr().out
