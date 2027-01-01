"""Hand-held paper: the board moves all the time, so the paper preset follows it at once."""
import numpy as np

from calypso.pipeline import Pipeline
from calypso.settings import load
from scenes import corner_error, render

START = np.float32([[600, 300], [1300, 340], [1280, 820], [620, 780]])
END = np.float32([[900, 420], [1420, 470], [1390, 800], [930, 760]])   # moved, tilted, smaller


def _run(preset):
    pipe = Pipeline(load(preset).validate())
    for k in range(40):
        t = min(k / 25, 1.0)                                      # moves over 25 frames, then holds
        q = (1 - t) * START + t * END
        r = pipe.process(render(q, markers=False, seed=k, glare=False).frame, now=k / 30)
    return r


def test_paper_preset_follows_a_moving_sheet():
    r = _run("paper")
    assert r.corners is not None and corner_error(r.corners, END) < 6
    assert r.board_view is not None

