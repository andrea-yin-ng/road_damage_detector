"""FCOS losses: finite for boxes / empty images / mixed batches, and sensible on perfect predictions.
Run: python -m pytest tests/test_losses.py"""
import math
import os
import sys

import pytest
import torch
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from src.loss.losses import FCOSLoss, centerness_target
from src.loss.targets import assign_targets
from src.model.detector import STRIDES, RoadDamageDetector, make_points

IMG = 320


def _cfg():
    with open(os.path.join(ROOT, "configs", "baseline.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["model"]["pretrained"] = False
    return cfg


def _t(boxes, labels):
    return {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.long)}


WITH_BOXES = _t([[40., 50., 120., 90.], [150., 150., 300., 310.], [10., 200., 250., 204.]], [0, 3, 1])
EMPTY = _t([], [])


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(42)
    return RoadDamageDetector(_cfg()).train()


@pytest.fixture(scope="module")
def crit():
    return FCOSLoss(_cfg())


def _run(model, crit, targets):
    model.zero_grad()
    out = model(torch.rand(len(targets), 3, IMG, IMG))
    res = crit(out, targets)
    res["loss"].backward()
    return res


def _finite_grads(model):
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    return len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_finite_with_boxes(model, crit):
    r = _run(model, crit, [WITH_BOXES])
    assert r["num_pos"] > 0
    for k in ("loss", "cls", "box", "ctr"):
        assert r[k].dim() == 0 and math.isfinite(r[k].item()), k
    assert r["box"] > 0 and r["ctr"] > 0
    assert _finite_grads(model)


def test_finite_empty_image(model, crit):
    r = _run(model, crit, [EMPTY])
    assert r["num_pos"] == 0
    assert math.isfinite(r["loss"].item())
    assert r["box"].item() == 0 and r["ctr"].item() == 0 and r["cls"] > 0
    assert _finite_grads(model)


def test_finite_mixed_batch(model, crit):
    r = _run(model, crit, [EMPTY, WITH_BOXES, EMPTY, WITH_BOXES])
    single = assign_targets(make_points([(IMG // s, IMG // s) for s in STRIDES], STRIDES, "cpu"),
                            STRIDES, [WITH_BOXES])["pos"].sum().item()
    assert r["num_pos"] == 2 * single
    assert math.isfinite(r["loss"].item()) and r["box"] > 0
    assert _finite_grads(model)


# --- hand-built predictions (no model) ------------------------------------------------------
def _fake_out(targets, cls_logit=-4.0, use_true_reg=False, correct_cls=False):
    """Per-level predictions; optionally reg = the assigned target, cls = +/-10 for the true class."""
    shapes = [(IMG // s, IMG // s) for s in STRIDES]
    pts = make_points(shapes, STRIDES, "cpu")
    t = assign_targets(pts, STRIDES, targets)
    B = len(targets)
    out = {"cls": [], "reg": [], "ctr": [], "points": pts, "strides": STRIDES}
    start = 0
    for h, w in shapes:
        sl = slice(start, start + h * w)
        cls = torch.full((B, 4, h, w), cls_logit)
        if correct_cls:
            onehot = torch.nn.functional.one_hot(t["labels"][:, sl], 5)[..., :4].float()
            cls = (onehot * 20 - 10).transpose(1, 2).reshape(B, 4, h, w)
        reg = (t["reg"][:, sl].transpose(1, 2).reshape(B, 4, h, w) if use_true_reg
               else torch.full((B, 4, h, w), 20.0))
        out["cls"].append(cls); out["reg"].append(reg.clamp(min=1e-3))
        out["ctr"].append(torch.zeros(B, 1, h, w))
        start += h * w
    return out


def test_perfect_prediction_gives_near_zero_box_and_cls(crit):
    targets = [WITH_BOXES, EMPTY]
    r = crit(_fake_out(targets, use_true_reg=True, correct_cls=True), targets)
    assert r["box"].item() < 1e-5
    assert r["cls"].item() < 1e-3
    bad = crit(_fake_out(targets), targets)
    assert bad["box"] > 0.1 and bad["cls"] > r["cls"]


def test_normalised_per_positive_cell(crit):
    """Two copies of an image -> twice the sums and twice the positives -> same loss."""
    one = crit(_fake_out([WITH_BOXES]), [WITH_BOXES])
    two = crit(_fake_out([WITH_BOXES, WITH_BOXES]), [WITH_BOXES, WITH_BOXES])
    for k in ("loss", "cls", "box", "ctr"):
        assert torch.allclose(one[k], two[k], rtol=1e-5), k


def test_all_empty_batch_not_divided_by_zero(crit):
    targets = [EMPTY, EMPTY]
    r = crit(_fake_out(targets), targets)
    assert r["num_pos"] == 0 and math.isfinite(r["loss"].item())
    # norm = 1, so cls = plain focal sum over every background cell
    from torchvision.ops import sigmoid_focal_loss
    n = sum((IMG // s) ** 2 for s in STRIDES)
    expect = sigmoid_focal_loss(torch.full((2 * n * 4,), -4.0), torch.zeros(2 * n * 4),
                                0.25, 2.0, reduction="sum")
    assert torch.allclose(r["cls"], expect, rtol=1e-4)


def test_centerness_target():
    c = centerness_target(torch.tensor([[10., 10., 10., 10.], [1., 5., 9., 5.], [2., 1., 8., 4.]]))
    assert torch.allclose(c, torch.tensor([1.0, math.sqrt(1 / 9), math.sqrt(2 / 8 * 1 / 4)]))


def test_only_giou_supported():
    cfg = _cfg(); cfg["loss"]["box_loss"] = "l1"
    with pytest.raises(ValueError):
        FCOSLoss(cfg)
