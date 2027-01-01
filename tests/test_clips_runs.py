"""Test clip tools: clips.toml, the marking tool and bench/runs.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

from calypso.clips import dump, load, save_truth, truth_at
from calypso.mark import Marks

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

Q = [[100.0, 50.0], [900.0, 80.0], [880.0, 600.0], [120.0, 640.0]]


def test_toml_round_trip(tmp_path):
    clips = [
        {
            "file": "a b.mp4",
            "angle": 30,
            "markers": True,
            "notes": 'glare "strong"',
            "distance_m": 2.5,
            "truth_frames": [0],
            "truth": [Q],
        }
    ]
    p = tmp_path / "clips.toml"
    p.write_text(dump(clips))
    assert load(p) == clips


def test_save_truth_adds_and_replaces(tmp_path):
    p = tmp_path / "clips" / "clips.toml"
    save_truth(p, "c.mp4", 0, Q)
    save_truth(p, "c.mp4", 300, np.float32(Q) + 40)
    save_truth(p, "c.mp4", 0, np.float32(Q) + 1)  # re-mark frame 0
    (c,) = load(p)
    assert c["truth_frames"] == [0, 300]
    assert c["truth"][0][0] == [101.0, 51.0]
    assert np.allclose(truth_at(c, 10), np.float32(Q) + 1)
    assert np.allclose(truth_at(c, 300), np.float32(Q) + 40)  # after the camera bump
    assert truth_at({"truth_frames": [5], "truth": [Q]}, 2) is None


def test_bad_toml_is_rejected(tmp_path):
    p = tmp_path / "clips.toml"
    p.write_text('[[clip]]\nfile = "a.mp4"\ntruth_frames = [0]\ntruth = [[[1, 2], [3, 4]]]\n')
    with pytest.raises(ValueError):
        load(p)


def test_marks_scale_undo_and_order():
    m = Marks(scale=0.5)
    for x, y in [(440, 300), (60, 320), (50, 25), (450, 40)]:  # display px, any order
        m.click(x, y)
    m.click(1, 1)  # Ignore clicks after the four reference corners
    q = m.corners()
    assert np.allclose(q, [[100, 50], [900, 80], [880, 600], [120, 640]])
    m.undo()
    assert m.corners() is None and len(m.points) == 3


def test_runs_on_demo_clips(tmp_path):
    import runs

    results = runs.main(["--demo", "--out", str(tmp_path), "--table", str(tmp_path / "runs.md")])
    assert len(results) == 3
    by = {r["file"]: r for r in results}
    assert by["demo_30deg_markers.mp4"]["correct"] > 0.95
    assert by["demo_55deg_person.mp4"]["correct"] > 0.95
    assert by["demo_30deg_edges_person.mp4"]["found"] > 0.9
    table = (tmp_path / "runs.md").read_text()
    assert table.count("| demo_") == 6 and "Median err" in table
    assert (tmp_path / "demo_30deg_markers.csv").exists()
    assert (tmp_path / "demo_30deg_markers_worst.jpg").exists()
    assert (tmp_path / "demo_30deg_markers_board_end.jpg").exists()
