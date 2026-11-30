"""FCOS target assignment on 3 hand-made boxes, using the detector's own points/strides.
Run: python -m pytest tests/test_targets.py
Also saves runs/debug_targets/three_boxes.png (one panel per level) to eyeball."""
import math
import os
import sys

import pytest
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from src.loss.targets import SIZE_RANGES, assign_targets, concat_levels, draw_assignment
from src.model.detector import STRIDES, RoadDamageDetector, make_points

IMG = 640
# 0: small box          -> only P3 (every max distance < 56)
# 1: wide box  160x40   (area 6400)  } they cross at x 160-200, y 400-440; the P4 cell at
# 2: tall box  40x170   (area 6800)  } (184, 424) fits BOTH on P4 -> must go to box 1 (smaller)
BOXES = torch.tensor([[96., 96., 152., 136.],
                      [100., 400., 260., 440.],
                      [160., 330., 200., 500.]])
LABELS = torch.tensor([3, 0, 1])


@pytest.fixture(scope="module")
def det_out():
    cfg = {"model": {"pretrained": False}}
    with torch.no_grad():
        return RoadDamageDetector(cfg).eval()(torch.rand(1, 3, IMG, IMG))


@pytest.fixture(scope="module")
def assigned(det_out):
    t = assign_targets(det_out["points"], det_out["strides"],
                       [{"boxes": BOXES, "labels": LABELS}])
    return {k: v[0] for k, v in t.items()}


def _level_of_each_cell(points):
    return torch.cat([torch.full((len(p),), i) for i, p in enumerate(points)])


def test_shapes(det_out, assigned):
    n = sum(len(p) for p in det_out["points"])
    assert n == sum((IMG // s) ** 2 for s in STRIDES)
    assert assigned["labels"].shape == (n,) and assigned["reg"].shape == (n, 4)
    assert assigned["pos"].dtype == torch.bool


def test_matches_brute_force(det_out, assigned):
    """Check every cell against a slow, obviously-correct loop over the rule."""
    pts = torch.cat(det_out["points"]).tolist()
    lvl = _level_of_each_cell(det_out["points"]).tolist()
    for i, ((x, y), L) in enumerate(zip(pts, lvl)):
        lo, hi = SIZE_RANGES[L]
        best, best_area = -1, math.inf
        for k, (x1, y1, x2, y2) in enumerate(BOXES.tolist()):
            d = (x - x1, y - y1, x2 - x, y2 - y)
            if min(d) > 0 and lo <= max(d) < hi and (x2 - x1) * (y2 - y1) < best_area:
                best, best_area = k, (x2 - x1) * (y2 - y1)
        assert assigned["gt_index"][i].item() == best, (i, x, y, L)
        if best >= 0:
            x1, y1, x2, y2 = BOXES[best].tolist()
            assert assigned["labels"][i].item() == LABELS[best].item()
            assert torch.allclose(assigned["reg"][i], torch.tensor([x - x1, y - y1, x2 - x, y2 - y]))
        else:
            assert assigned["labels"][i].item() == 4 and assigned["reg"][i].abs().sum() == 0


def test_positives_inside_boxes_and_right_level(det_out, assigned):
    pts = torch.cat(det_out["points"])
    lvl = _level_of_each_cell(det_out["points"])
    pos = assigned["pos"]
    assert pos.any()
    for i in pos.nonzero().flatten().tolist():
        x1, y1, x2, y2 = BOXES[assigned["gt_index"][i]].tolist()
        x, y = pts[i].tolist()
        assert x1 < x < x2 and y1 < y < y2
        lo, hi = SIZE_RANGES[lvl[i]]
        assert lo <= assigned["reg"][i].max().item() < hi


def test_small_box_only_on_p3(det_out, assigned):
    lvl = _level_of_each_cell(det_out["points"])
    on = lvl[assigned["gt_index"] == 0]
    assert len(on) > 0 and (on == 0).all()
    # 56x40 box at stride 8 -> 7 x 5 cell centres inside it
    assert len(on) == 35


def test_tie_goes_to_smaller_box(det_out, assigned):
    pts = torch.cat(det_out["points"])
    lvl = _level_of_each_cell(det_out["points"])
    i = ((pts == torch.tensor([184., 424.])).all(1) & (lvl == 1)).nonzero().item()  # P4 cell
    assert assigned["gt_index"][i].item() == 1
    assert assigned["labels"][i].item() == 0
    assert assigned["reg"][i].tolist() == [84., 24., 76., 16.]


def test_every_box_gets_a_positive(assigned):
    assert set(assigned["gt_index"][assigned["pos"]].tolist()) == {0, 1, 2}


def test_empty_image_and_batch():
    pts = make_points([(IMG // s, IMG // s) for s in STRIDES], STRIDES, "cpu")
    empty = {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)}
    t = assign_targets(pts, STRIDES, [empty, {"boxes": BOXES, "labels": LABELS}])
    assert t["labels"].shape[0] == 2
    assert not t["pos"][0].any() and (t["labels"][0] == 4).all() and (t["gt_index"][0] == -1).all()
    assert t["pos"][1].sum() > 0


def test_concat_levels_matches_point_order(det_out):
    """Predictions flattened with concat_levels line up cell-for-cell with the targets."""
    pts = det_out["points"]
    as_maps = [p.t().reshape(1, 2, IMG // s, IMG // s) for p, s in zip(pts, STRIDES)]
    assert torch.equal(concat_levels(as_maps)[0], torch.cat(pts))
    assert concat_levels(det_out["cls"]).shape == (1, len(torch.cat(pts)), 4)


def test_save_picture(det_out, assigned):
    out_dir = os.path.join(ROOT, "runs", "debug_targets")
    os.makedirs(out_dir, exist_ok=True)
    path = draw_assignment(det_out["points"], det_out["strides"], BOXES, assigned["gt_index"],
                           os.path.join(out_dir, "three_boxes.png"), IMG)
    assert os.path.getsize(path) > 0


# --- nearest-cell fallback ---------------------------------------------------------------
# 300x6 horizontal crack. Every cell inside has max distance >= 150 -> P5/P6, whose cell
# centres (y = 304, 336 / 288, 352) all miss the 310..316 strip, so the plain rule gives it 0.
THIN = torch.tensor([[100., 310., 400., 316.]])


def _pts():
    return make_points([(IMG // s, IMG // s) for s in STRIDES], STRIDES, "cpu")


def test_thin_box_had_no_positives_without_fallback():
    t = assign_targets(_pts(), STRIDES, [{"boxes": THIN, "labels": torch.tensor([0])}],
                       fallback=False)
    assert t["pos"].sum() == 0


def test_thin_box_gets_nearest_p3_cell():
    pts = _pts()
    t = assign_targets(pts, STRIDES, [{"boxes": THIN, "labels": torch.tensor([0])}])
    assert t["pos"][0].sum() == 1 and t["fallback"][0].sum() == 1
    i = t["pos"][0].nonzero().item()
    assert i < len(pts[0])                                     # a P3 cell
    # box centre (250, 313); nearest P3 centre (4 + 8k) is (252, 316)
    assert pts[0][i].tolist() == [252., 316.]
    assert t["gt_index"][0, i] == 0 and t["labels"][0, i] == 0
    # raw ltrb = (152, 6, 148, 0): the 0 bottom distance is replaced by 1 px
    assert t["reg"][0, i].tolist() == [152., 6., 148., 1.]


def test_fallback_clamps_negative_distance_to_one_pixel():
    # 2 px tall strip; nearest P3 centre y = 316 lies 2 px BELOW it -> raw b = -2
    box = torch.tensor([[100., 312., 400., 314.]])
    t = assign_targets(_pts(), STRIDES, [{"boxes": box, "labels": torch.tensor([1])}])
    i = t["pos"][0].nonzero().item()
    assert t["fallback"][0, i]
    assert t["reg"][0, i].tolist() == [152., 4., 148., 1.]


def test_fallback_does_not_steal_a_positive_cell():
    small = torch.tensor([[240., 300., 270., 330.]])          # owns P3 cell (252, 316) normally
    t = assign_targets(_pts(), STRIDES, [{"boxes": torch.cat([small, THIN]),
                                          "labels": torch.tensor([3, 0])}])
    g = t["gt_index"][0]
    assert (g == 1).sum() == 0                                 # thin box stays without a cell
    assert not t["fallback"][0].any()
    i = ((torch.cat(_pts()) == torch.tensor([252., 316.])).all(1)).nonzero()[0].item()
    assert g[i] == 0


def test_all_positive_distances_valid_with_fallback():
    boxes = torch.cat([BOXES, THIN + torch.tensor([0., 100., 0., 100.])])
    t = assign_targets(_pts(), STRIDES, [{"boxes": boxes, "labels": torch.tensor([3, 0, 1, 0])}])
    assert (t["reg"][0][t["pos"][0]] > 0).all()
    assert set(t["gt_index"][0][t["pos"][0]].tolist()) == {0, 1, 2, 3}
