"""Seed configs differ from baseline only in name and seed; spread maths.
Run: python -m pytest tests/test_seed_spread.py"""
import os
import sys

import numpy as np
import pytest
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import seed_spread as SS


def _load(p):
    with open(os.path.join(ROOT, p)) as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize("seed", [43, 44])
def test_seed_config_is_baseline_with_new_seed(seed):
    base = _load("configs/baseline.yaml")
    cfg = _load(f"configs/seeds/baseline_s{seed}.yaml")
    assert cfg["name"] == f"run1_baseline_s{seed}" and cfg["seed"] == seed
    for k in ("name", "seed"):
        base.pop(k), cfg.pop(k)
    assert cfg == base


def _row(f1, ap50, pc, fa):
    return {"test_f1": f1, "test_AP50": ap50, "false_alarms_per_image": fa,
            "test_per_class_AP50": dict(zip(SS.CLASS_NAMES, pc))}


def test_spread_min_max_std():
    rows = [_row(0.44, 0.36, [0.1, 0.2, 0.3, 0.4], 0.30),
            _row(0.46, 0.38, [0.2, 0.2, 0.3, None], 0.20),
            _row(0.45, 0.34, [0.3, 0.2, 0.3, 0.5], 0.40)]
    sp = SS.spread(rows)
    f1 = sp["F1@0.5"]
    assert f1["min"] == 0.44 and f1["max"] == 0.46
    assert np.isclose(f1["range"], 0.02) and np.isclose(f1["std"], 0.01)      # sample std
    assert np.isclose(sp["False alarms / image"]["std"], 0.1)
    assert np.isclose(sp["D10 AP50"]["std"], 0.0)
    assert sp["D40 AP50"]["std"] is None                                      # a missing AP
    assert set(sp) == {"F1@0.5", "AP50", "D00 AP50", "D10 AP50", "D20 AP50", "D40 AP50",
                       "False alarms / image"}
