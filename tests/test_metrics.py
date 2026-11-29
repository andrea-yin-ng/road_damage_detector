"""Metrics sanity: ground truth as predictions -> 1.0, no predictions -> 0, and hand cases.
Run: python -m pytest tests/test_metrics.py"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.eval.metrics import (box_iou, choose_threshold, coco_map, f1_at_iou,
                              false_alarms_per_image, match_predictions)

GTS = {
    0: {"boxes": np.array([[10, 10, 60, 40], [100, 100, 300, 140]], float), "labels": np.array([0, 1])},
    1: {"boxes": np.array([[50, 50, 150, 200]], float), "labels": np.array([2])},
    2: {"boxes": np.array([[200, 30, 260, 80], [20, 300, 400, 330], [400, 400, 450, 470]], float),
        "labels": np.array([3, 0, 2])},
    3: {"boxes": np.zeros((0, 4)), "labels": np.zeros(0, int)},       # empty road
    4: {"boxes": np.zeros((0, 4)), "labels": np.zeros(0, int)},       # empty road
}
SIZES = {i: (600, 600) for i in GTS}


def _as_preds(gts, score=1.0):
    return {i: {"boxes": g["boxes"].copy(), "scores": np.full(len(g["boxes"]), score),
                "labels": g["labels"].copy()} for i, g in gts.items()}


def _p(boxes, scores, labels):
    return {"boxes": np.array(boxes, float).reshape(-1, 4), "scores": np.array(scores, float),
            "labels": np.array(labels, int)}


def test_ground_truth_as_predictions_is_perfect():
    preds = _as_preds(GTS)
    f = f1_at_iou(preds, GTS, score_thresh=0.5)
    assert f["f1"] == 1.0 and f["fp"] == 0 and f["fn"] == 0 and f["tp"] == 6
    m = coco_map(preds, GTS, SIZES)
    assert m["mAP"] == pytest.approx(1.0) and m["AP50"] == pytest.approx(1.0)
    assert all(v == pytest.approx(1.0) for v in m["per_class_AP50"].values())
    assert false_alarms_per_image(preds, GTS, 0.5)["false_alarms_per_image"] == 0.0


def test_no_predictions_is_zero():
    for preds in ({}, {i: _p([], [], []) for i in GTS}):
        f = f1_at_iou(preds, GTS, score_thresh=0.5)
        assert f["f1"] == 0.0 and f["tp"] == 0 and f["fn"] == 6
        m = coco_map(preds, GTS, SIZES)
        assert m["mAP"] == 0.0 and m["AP50"] == 0.0
        assert all(v == 0.0 for v in m["per_class_AP50"].values())
        assert false_alarms_per_image(preds, GTS, 0.5)["false_alarms_per_image"] == 0.0


def test_iou_must_be_strictly_above_half():
    g = {0: {"boxes": np.array([[0, 0, 100, 100]], float), "labels": np.array([0])}}
    half = _p([[0, 0, 100, 50]], [0.9], [0])                 # IoU exactly 0.5
    assert box_iou(half["boxes"], g[0]["boxes"])[0, 0] == pytest.approx(0.5)
    assert f1_at_iou({0: half}, g, 0.1)["tp"] == 0
    above = _p([[0, 0, 100, 51]], [0.9], [0])                # IoU 0.51
    assert f1_at_iou({0: above}, g, 0.1)["tp"] == 1


def test_class_must_match_and_duplicates_are_false_positives():
    g = {0: {"boxes": np.array([[0, 0, 100, 100]], float), "labels": np.array([1])}}
    wrong = f1_at_iou({0: _p([[0, 0, 100, 100]], [0.9], [0])}, g, 0.1)
    assert (wrong["tp"], wrong["fp"], wrong["fn"]) == (0, 1, 1)
    dup = f1_at_iou({0: _p([[0, 0, 100, 100], [2, 2, 100, 100]], [0.9, 0.8], [1, 1])}, g, 0.1)
    assert (dup["tp"], dup["fp"], dup["fn"]) == (1, 1, 0)
    assert dup["precision"] == 0.5 and dup["recall"] == 1.0 and dup["f1"] == pytest.approx(2 / 3)


def test_higher_score_gets_the_match():
    g = {0: {"boxes": np.array([[0, 0, 100, 100]], float), "labels": np.array([0])}}
    preds = {0: _p([[0, 0, 100, 80], [0, 0, 100, 100]], [0.3, 0.9], [0, 0])}
    scores, tp, n = match_predictions(preds, g)
    assert n == 1 and dict(zip(scores.tolist(), tp.tolist())) == {0.9: True, 0.3: False}


def test_false_alarms_per_image():
    preds = _as_preds(GTS)
    preds[3] = _p([[0, 0, 10, 10], [5, 5, 20, 20], [1, 1, 9, 9]], [0.9, 0.6, 0.2], [0, 1, 0])
    preds[4] = _p([[0, 0, 10, 10]], [0.7], [3])
    fa = false_alarms_per_image(preds, GTS, 0.5)
    assert fa == {"false_alarms_per_image": 1.5, "n_empty_images": 2, "n_boxes_on_empty": 3}
    assert false_alarms_per_image(preds, GTS, 0.95)["false_alarms_per_image"] == 0.0


def test_choose_threshold_and_curve_match_f1_at_iou():
    preds = _as_preds(GTS, score=0.8)
    preds[3] = _p([[0, 0, 10, 10]], [0.6], [0])              # false alarm at 0.6
    preds[1]["scores"][:] = 0.4                              # a true positive at 0.4
    t, best, curve = choose_threshold(preds, GTS)
    # 6 real boxes; TPs at 0.8 (x5) and 0.4, one FP at 0.6:
    #   t <= 0.40 : TP 6 FP 1 FN 0 -> F1 12/13 = .923  (best; ties go to the lowest t)
    #   0.41-0.60 : TP 5 FP 1 FN 1 -> F1 .833
    #   0.61-0.80 : TP 5 FP 0 FN 1 -> F1 10/11 = .909
    assert t == pytest.approx(0.05) and best["f1"] == pytest.approx(12 / 13)
    for tt, f in curve:
        assert f == pytest.approx(f1_at_iou(preds, GTS, tt)["f1"])


def test_class_without_ground_truth_reports_none():
    g = {0: {"boxes": np.array([[0, 0, 50, 50]], float), "labels": np.array([0])}}
    m = coco_map(_as_preds(g), g, {0: (100, 100)})
    assert m["per_class_AP50"]["D00"] == pytest.approx(1.0)
    assert m["per_class_AP50"]["D40"] is None
