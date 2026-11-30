"""Selection rules and drawing for scripts/compare_figures.py, on hand-made predictions.
Run: python -m pytest tests/test_compare_figures.py"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import compare_figures as C


def _p(boxes, scores, labels):
    return {"boxes": np.array(boxes, float).reshape(-1, 4), "scores": np.array(scores, float),
            "labels": np.array(labels, int)}


EMPTY = {"boxes": np.zeros((0, 4)), "labels": np.zeros(0, int)}
BOX = [10, 10, 50, 50]


def test_false_alarm_only_in_a():
    gts = {1: EMPTY, 2: EMPTY, 3: EMPTY, 4: {"boxes": np.array([BOX], float), "labels": np.array([0])}}
    a = {1: _p([BOX], [0.60], [0]),                 # A alarms, B silent -> picked
         2: _p([BOX, BOX], [0.55, 0.90], [0, 1]),   # A alarms harder -> picked first
         3: _p([BOX], [0.40], [0]),                 # below A's threshold -> no
         4: _p([BOX], [0.99], [0])}                 # damage image -> never
    b = {1: _p([BOX], [0.30], [0]),                 # below B's threshold: counts as none
         2: _p([], [], []),
         3: _p([], [], [])}
    assert C.false_alarm_only_in_a(gts, a, 0.5, b, 0.49) == [2, 1]
    b[1] = _p([BOX], [0.49], [0])                   # exactly at threshold -> B has a box
    assert C.false_alarm_only_in_a(gts, a, 0.5, b, 0.49) == [2]


def test_both_correct():
    g1 = {"boxes": np.array([BOX, [100, 100, 200, 140]], float), "labels": np.array([0, 3])}
    g2 = {"boxes": np.array([BOX], float), "labels": np.array([1])}
    gts = {1: g1, 2: g2, 3: dict(g2), 9: EMPTY}
    good1 = _p([BOX, [102, 100, 200, 140]], [0.8, 0.7], [0, 3])
    a = {1: good1, 2: _p([BOX], [0.9], [1]), 3: _p([BOX], [0.9], [0])}      # 3: wrong class
    b = {1: good1, 2: _p([BOX], [0.9], [1]), 3: _p([BOX], [0.9], [1])}
    assert C.both_correct(gts, a, 0.5, b, 0.5) == [1, 2]                   # most boxes first
    b[2] = _p([BOX, [300, 300, 340, 340]], [0.9, 0.6], [1, 2])              # extra box -> out
    assert C.both_correct(gts, a, 0.5, b, 0.5) == [1]
    b[2] = _p([BOX], [0.45], [1])                                           # below threshold -> missed
    assert C.both_correct(gts, a, 0.5, b, 0.5) == [1]


def test_draw_pair(tmp_path):
    img = tmp_path / "x.jpg"
    Image.new("RGB", (600, 400), (90, 90, 90)).save(img)
    gt = {"boxes": np.array([BOX], float), "labels": np.array([0])}
    out = C.draw_pair(str(img), gt, [("Run 1", _p([BOX], [0.7], [0])), ("Run 3", _p([], [], []))],
                      str(tmp_path / "fig" / "compare_1.png"), width=300)
    im = Image.open(out)
    assert im.size[0] == 2 * 300 + 12 and im.size[1] > 200
