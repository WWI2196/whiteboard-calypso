"""Viewing angle and distance from the board corners (H = K [r1 r2 t])."""

import numpy as np
import pytest

from calypso.geometry import board_pose, camera_matrix
from calypso.pipeline import Pipeline
from calypso.settings import load
from scenes import camera_corners, render

SIZE = (1920, 1080)


def true_angle(yaw, pitch):
    """Angle between the board normal R[:, 2] and the optical axis (board centred on it)."""
    import cv2
    R, _ = cv2.Rodrigues(np.array([np.radians(pitch), np.radians(yaw), 0.0]))
    return np.degrees(np.arccos(abs(R[2, 2])))


@pytest.mark.parametrize("yaw", [0, 15, 30, 45, 60])
@pytest.mark.parametrize("pitch", [0, 8])
def test_exact_with_a_known_camera_matrix(yaw, pitch):
    p = board_pose(camera_corners(yaw, pitch), SIZE, camera_matrix(1400, SIZE), (120, 90))
    assert p.source == "calibrated"
    assert p.angle_deg == pytest.approx(true_angle(yaw, pitch), abs=0.1)
    assert p.distance_cm == pytest.approx(300, rel=0.002)


@pytest.mark.parametrize("yaw", [0, 15, 30, 45, 60])
@pytest.mark.parametrize("pitch", [0, 8])
def test_close_without_calibration(yaw, pitch):
    p = board_pose(camera_corners(yaw, pitch), SIZE, board_size=(120, 90))
    assert p.angle_deg == pytest.approx(true_angle(yaw, pitch), abs=1.0)
    assert p.distance_cm == pytest.approx(300, rel=0.03)
    # Yaw or pitch alone leaves one pair of sides parallel: focal can't be estimated.
    assert p.source == ("estimated" if yaw and pitch else "assumed")


def test_no_board_size_gives_angle_but_no_distance():
    p = board_pose(camera_corners(40, 8), SIZE)
    assert p.distance_cm is None
    assert p.angle_deg == pytest.approx(true_angle(40, 8), abs=1.0)


@pytest.mark.parametrize("yaw", [30, 50])
@pytest.mark.parametrize("markers", [True, False])
def test_pipeline_reports_the_viewing_angle(yaw, markers):
    from scenes import BOARD_W, MARKER, MARGIN
    corners = camera_corners(yaw, 8, distance_cm=260, board_cm=(120, 90))
    s = load("classroom")
    if markers:
        s.board.size_cm, s.board.marker_cm, s.board.margin_cm = "120x90", MARKER / 10, MARGIN / 10
    else:
        s.detect.method = "edges"
    s.validate()
    pipe = Pipeline(s)
    for k in range(5):
        r = pipe.process(render(corners, markers=markers, seed=k).frame, now=k / 30)
    assert r.pose is not None
    assert r.pose.angle_deg == pytest.approx(true_angle(yaw, 8), abs=2.0)
    if markers:
        assert r.pose.distance_cm == pytest.approx(260, rel=0.05)
    assert BOARD_W == 1200
